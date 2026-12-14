import os
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ---------------------#
# 1. BPE Tokenization (SentencePiece)
# ---------------------#
spm.SentencePieceTrainer.Train("--input=en2cn/train_en.txt --model_prefix=en_bpe --vocab_size=16000 --model_type=bpe --character_coverage=1.0 --unk_id=0 --pad_id=1 --bos_id=2 --eos_id=3")
spm.SentencePieceTrainer.Train("--input=en2cn/train_zh.txt --model_prefix=zh_bpe --vocab_size=16000 --model_type=bpe --character_coverage=0.9995 --unk_id=0 --pad_id=1 --bos_id=2 --eos_id=3")

sp_en = spm.SentencePieceProcessor()
sp_en.load("en_bpe.model")
sp_cn = spm.SentencePieceProcessor()
sp_cn.load("zh_bpe.model")


def tokenize_en(text):
    return sp_en.encode(text, out_type=int)


def tokenize_cn(text):
    return sp_cn.encode(text, out_type=int)


PAD_ID = sp_en.pad_id()
UNK_ID = sp_en.unk_id()
BOS_ID = sp_en.bos_id()
EOS_ID = sp_en.eos_id()


# ---------------------#
# 2. Dataset & DataLoader
# ---------------------#
# class TranslationDataset(Dataset):
#     def __init__(self, src_file, trg_file, src_tokenizer, trg_tokenizer, max_len=100):
#         with open(src_file, encoding="utf-8") as f:
#             src_lines = f.read().splitlines()
#         with open(trg_file, encoding="utf-8") as f:
#             trg_lines = f.read().splitlines()
#         assert len(src_lines) == len(trg_lines)

#         self.pairs = []
#         self.src_tokenizer = src_tokenizer
#         self.trg_tokenizer = trg_tokenizer

#         for src, trg in zip(src_lines, trg_lines):
#             # FIX: BOS_ID/EOS_ID 是 int，tokenizer 返回 list，必须用列表拼接
#             src_ids = [BOS_ID] + self.src_tokenizer(src) + [EOS_ID]
#             trg_ids = [BOS_ID] + self.trg_tokenizer(trg) + [EOS_ID]
#             if len(src_ids) <= max_len and len(trg_ids) <= max_len:
#                 self.pairs.append((src_ids, trg_ids))

#     def __len__(self):
#         return len(self.pairs)

#     def __getitem__(self, idx):
#         src_ids, trg_ids = self.pairs[idx]
#         return torch.LongTensor(src_ids), torch.LongTensor(trg_ids)

#     @staticmethod
#     def collate_fn(batch):
#         src_batch, trg_batch = zip(*batch)
#         src_lens = [len(x) for x in src_batch]
#         trg_lens = [len(x) for x in trg_batch]
#         src_pad = nn.utils.rnn.pad_sequence(src_batch, padding_value=PAD_ID)
#         trg_pad = nn.utils.rnn.pad_sequence(trg_batch, padding_value=PAD_ID)
#         return src_pad, trg_pad, src_lens, trg_lens

class TranslationDataset(Dataset):
    def __init__(self, src_file, trg_file, src_tokenizer, trg_tokenizer, max_len=100):
        with open(src_file, encoding="utf-8") as f:
            src_lines = [line.rstrip("\n") for line in f]
        with open(trg_file, encoding="utf-8") as f:
            trg_lines = [line.rstrip("\n") for line in f]
        assert len(src_lines) == len(trg_lines)

        self.src_tokenizer = src_tokenizer
        self.trg_tokenizer = trg_tokenizer
        self.max_len = max_len

        # BOS + ids + EOS 的总长 <= max_len，即 ids 本身 <= max_len - 2
        limit = max_len - 2

        self.src_lines = []
        self.trg_lines = []
        total = len(src_lines)
        dropped = 0

        for i, (s, t) in enumerate(zip(src_lines, trg_lines)):
            s_len = len(src_tokenizer(s))   # 临时 list，用完立即回收
            t_len = len(trg_tokenizer(t))
            if s_len <= limit and t_len <= limit:
                self.src_lines.append(s)
                self.trg_lines.append(t)
            else:
                dropped += 1
            if (i + 1) % 1_000_000 == 0:
                print(f"[filter] {i + 1}/{total}, kept={len(self.src_lines)}, dropped={dropped}")

        print(f"[filter] done: kept {len(self.src_lines)}/{total}, dropped {dropped}")

        
    def __len__(self):
        return len(self.src_lines)

    
    def _encode(self, tokenizer, text):
        ids = tokenizer(text)
        if len(ids) > self.max_len - 2:   # 兜底，理论上不会触发
            ids = ids[:self.max_len - 2]
        return [BOS_ID] + ids + [EOS_ID]

    
    def __getitem__(self, idx):
        src_ids = self._encode(self.src_tokenizer, self.src_lines[idx])
        trg_ids = self._encode(self.trg_tokenizer, self.trg_lines[idx])
        return torch.LongTensor(src_ids), torch.LongTensor(trg_ids)

    
    @staticmethod
    def collate_fn(batch):
        src_batch, trg_batch = zip(*batch)
        src_lens = [len(x) for x in src_batch]
        trg_lens = [len(x) for x in trg_batch]
        src_pad = nn.utils.rnn.pad_sequence(src_batch, padding_value=PAD_ID)
        trg_pad = nn.utils.rnn.pad_sequence(trg_batch, padding_value=PAD_ID)
        return src_pad, trg_pad, src_lens, trg_lens


# ---------------------#
# 3. Model Definitions with Attention
# ---------------------#
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, n_layers=3):
        super().__init__()  # FIX: 原来缺少 super().__init__()
        self.n_layers = n_layers
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.bi_lstm = nn.LSTM(emb_dim, hid_dim, n_layers, bidirectional=True)
        self.fc_hidden = nn.ModuleList([nn.Linear(hid_dim * 2, hid_dim) for _ in range(n_layers)])
        self.fc_cell = nn.ModuleList([nn.Linear(hid_dim * 2, hid_dim) for _ in range(n_layers)])

    def forward(self, src_batch, src_lens):
        embedded_batch = self.embedding(src_batch)
        packed = nn.utils.rnn.pack_padded_sequence(embedded_batch, src_lens, enforce_sorted=False)
        outputs, (hidden, cell) = self.bi_lstm(packed)

        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs)
        hidden = hidden.view(self.n_layers, 2, -1, hidden.size(2))
        cell = cell.view(self.n_layers, 2, -1, cell.size(2))  # FIX: cell.size() -> cell.size(2)

        final_hidden = []
        final_cell = []
        for layer in range(self.n_layers):
            # FIX: hidden[layer][-2]. hidden[layer][-1] 中的 . 改为 ,
            h_cat = torch.cat((hidden[layer][-2], hidden[layer][-1]), dim=1)
            c_hat = torch.cat((cell[layer][-2], cell[layer][-1]), dim=1)

            h_layer = torch.tanh(self.fc_hidden[layer](h_cat)).unsqueeze(0)
            c_layer = torch.tanh(self.fc_cell[layer](c_hat)).unsqueeze(0)

            final_hidden.append(h_layer)
            final_cell.append(c_layer)

        hidden_concat = torch.cat(final_hidden, dim=0)
        cell_concat = torch.cat(final_cell, dim=0)

        return outputs, hidden_concat, cell_concat


class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.attn = nn.Linear(hid_dim * 2 + hid_dim, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs, mask):
        hidden = hidden.permute(1, 0, 2)
        encoder_outputs = encoder_outputs.permute(1, 0, 2)

        src_len = encoder_outputs.shape[1]
        hidden = hidden.repeat(1, src_len, 1)

        # FIX: torch.cat 第一个参数必须是 tuple/list，且 dim 是关键字参数
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)
        attention = attention.masked_fill(mask == 0, -1e10)
        return torch.softmax(attention, dim=1)


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, attention, n_layers):
        super().__init__()
        self.vocab_size = vocab_size
        self.attention = attention
        self.n_layers = n_layers
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(hid_dim * 2 + emb_dim, hid_dim, n_layers)
        self.fc_out = nn.Linear(hid_dim * 3, vocab_size)

    def forward(self, token_batch, hidden, cell, encoder_outputs, mask):
        token_batch = token_batch.unsqueeze(0)
        embedded_batch = self.embedding(token_batch)

        last_hidden = hidden[-1].unsqueeze(0)
        a = self.attention(last_hidden, encoder_outputs, mask)
        a = a.unsqueeze(1)

        encoder_outputs = encoder_outputs.permute(1, 0, 2)
        weight = torch.bmm(a, encoder_outputs)
        weight = weight.permute(1, 0, 2)
        lstm_input = torch.cat((embedded_batch, weight), dim=2)
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))

        output = output.squeeze(0)
        weight = weight.squeeze(0)
        # FIX: torch.cat((output, weight), dim=1)
        prediction = self.fc_out(torch.cat((output, weight), dim=1))

        return prediction, hidden, cell, a.squeeze(1)


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src_batch, src_lens, trg_batch):
        batch_size = trg_batch.shape[1]
        max_len = trg_batch.shape[0]
        vocab_size = self.decoder.vocab_size

        encoder_outputs, hidden, cell = self.encoder(src_batch, src_lens)

        token_batch = trg_batch[0]
        mask = (src_batch != PAD_ID).permute(1, 0)
        # FIX: torch.zero -> torch.zeros
        outputs = torch.zeros(max_len, batch_size, vocab_size).to(self.device)

        for t in range(1, max_len):
            output, hidden, cell, _ = self.decoder(
                token_batch, hidden, cell, encoder_outputs, mask
            )
            outputs[t] = output
            token_batch = trg_batch[t]

        return outputs


def train(model, iterator, optimizer, criterion):
    model.train()
    epoch_loss = 0
    step_loss = 0
    step_count = 0

    for i, (src_batch, trg_batch, src_lens, _) in enumerate(iterator):
        # FIX: trg_batch(model.device) -> trg_batch.to(model.device)
        src_batch, trg_batch = src_batch.to(model.device), trg_batch.to(model.device)
        optimizer.zero_grad()

        output = model(src_batch, src_lens, trg_batch)
        output_dim = output.shape[-1]
        output = output[1:].view(-1, output_dim)
        trg_batch = trg_batch[1:].view(-1)
        loss = criterion(output, trg_batch)
        loss.backward()
        optimizer.step()

        step_loss += loss.item()
        epoch_loss += loss.item()
        step_count += 1

        if (i + 1) % 100 == 0:
            avg_step_loss = step_loss / step_count
            print(f"Step [{i + 1}/{len(iterator)}] | Loss: {avg_step_loss:.4f}")
            step_loss = 0
            step_count = 0

    # FIX: return 移出 for 循环
    return epoch_loss / len(iterator)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = TranslationDataset(
        "en2cn/train_en.txt", "en2cn/train_zh.txt", tokenize_en, tokenize_cn
    )
    loader = DataLoader(
        dataset, batch_size=32, shuffle=True,
        collate_fn=TranslationDataset.collate_fn,
    )

    INPUT_DIM = sp_en.get_piece_size()
    OUTPUT_DIM = sp_cn.get_piece_size()
    ENC_EMB_DIM = 512
    DEC_EMB_DIM = 512
    HID_DIM = 512
    N_LAYERS = 3  # FIX: 统一 encoder/decoder 的层数

    attention = Attention(HID_DIM).to(device)
    encoder = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, N_LAYERS).to(device)
    # FIX: Decoder 原来少传了 n_layers
    decoder = Decoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, attention, N_LAYERS).to(device)
    model = Seq2Seq(encoder, decoder, device).to(device)

    # FIX: 首次训练时权重文件不存在，不能无条件 load
    if os.path.exists("seq2seq_bpe_attention.pt"):
        model.load_state_dict(torch.load("seq2seq_bpe_attention.pt", map_location=device))

    optimizer = optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    N_EPOCHS = 1

    for epoch in range(N_EPOCHS):
        loss = train(model, loader, optimizer, criterion)
        print(f"Epoch {epoch + 1}/{N_EPOCHS} | Loss: {loss:.4f}")
        torch.save(model.state_dict(), "seq2seq_bpe_attention.pt")