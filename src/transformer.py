import math
import torch
import torch.nn as nn


MODEL_B_CONFIG = {
    "name": "modelo_b_transformer_compacto",
    "d_model": 128,
    "num_heads": 4,
    "d_ff": 512,
    "num_layers": 2,
    "dropout": 0.1,
    "max_seq_len": 256,
}

MODEL_C_CONFIG = {
    "name": "modelo_c_transformer_base",
    "d_model": 512,
    "num_heads": 8,
    "d_ff": 2048,
    "num_layers": 6,
    "dropout": 0.1,
    "max_seq_len": 256,
}


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_seq_len=256, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # (1, max_seq_len, d_model) para tensores batch_first=True
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class PositionFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(torch.relu(self.fc1(x))))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model debe ser divisible por num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def scale_dot_product(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            fill_val = -1e4 if scores.dtype == torch.float16 else -1e9
            scores = scores.masked_fill(mask == 0, fill_val)
        attn = torch.softmax(scores, dim=-1)
        output = torch.matmul(self.dropout(attn), V)
        return output, attn

    def forward(self, Q, K, V, mask=None, return_attn=False):
        batch_size = Q.size(0)

        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        out, attn = self.scale_dot_product(Q, K, V, mask=mask)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        out = self.W_o(out)

        if return_attn:
            return out, attn
        return out


class EncoderSubLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, pre_ln=False):
        super().__init__()
        self.pre_ln = pre_ln
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, source_mask=None):
        if self.pre_ln:
            x_norm = self.norm1(x)
            x = x + self.dropout1(self.self_attn(x_norm, x_norm, x_norm, mask=source_mask))
            x = x + self.dropout2(self.ffn(self.norm2(x)))
        else:
            x = self.norm1(x + self.dropout1(self.self_attn(x, x, x, mask=source_mask)))
            x = self.norm2(x + self.dropout2(self.ffn(x)))
        return x


class Encoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1, pre_ln=False):
        super().__init__()
        self.pre_ln = pre_ln
        self.layers = nn.ModuleList(
            [EncoderSubLayer(d_model, num_heads, d_ff, dropout, pre_ln=pre_ln) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model) if pre_ln else None

    def forward(self, x, source_mask=None):
        for layer in self.layers:
            x = layer(x, source_mask=source_mask)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x


class DecoderSubLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, pre_ln=False):
        super().__init__()
        self.pre_ln = pre_ln
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, encoder_out, source_mask=None, target_mask=None, return_attn=False):
        if self.pre_ln:
            x_norm = self.norm1(x)
            x = x + self.dropout1(self.self_attn(x_norm, x_norm, x_norm, mask=target_mask))

            x_norm = self.norm2(x)
            if return_attn:
                cross_out, attn = self.cross_attn(
                    x_norm, encoder_out, encoder_out, mask=source_mask, return_attn=True
                )
            else:
                cross_out = self.cross_attn(x_norm, encoder_out, encoder_out, mask=source_mask)
                attn = None
            x = x + self.dropout2(cross_out)
            x = x + self.dropout3(self.ffn(self.norm3(x)))
        else:
            x = self.norm1(x + self.dropout1(self.self_attn(x, x, x, mask=target_mask)))
            if return_attn:
                cross_out, attn = self.cross_attn(
                    x, encoder_out, encoder_out, mask=source_mask, return_attn=True
                )
            else:
                cross_out = self.cross_attn(x, encoder_out, encoder_out, mask=source_mask)
                attn = None
            x = self.norm2(x + self.dropout2(cross_out))
            x = self.norm3(x + self.dropout3(self.ffn(x)))

        if return_attn:
            return x, attn
        return x


class Decoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1, pre_ln=False):
        super().__init__()
        self.pre_ln = pre_ln
        self.layers = nn.ModuleList(
            [DecoderSubLayer(d_model, num_heads, d_ff, dropout, pre_ln=pre_ln) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model) if pre_ln else None

    def forward(self, x, encoder_out, source_mask=None, target_mask=None, return_attn=False):
        last_attn = None
        for i, layer in enumerate(self.layers):
            want_attn = return_attn and (i == len(self.layers) - 1)
            if want_attn:
                x, last_attn = layer(
                    x, encoder_out, source_mask=source_mask, target_mask=target_mask, return_attn=True
                )
            else:
                x = layer(x, encoder_out, source_mask=source_mask, target_mask=target_mask, return_attn=False)

        if self.final_norm is not None:
            x = self.final_norm(x)
        if return_attn:
            return x, last_attn
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=2,
        dropout=0.1,
        max_seq_len=256,
        pad_idx=0,
        pre_ln=False,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.scale = math.sqrt(d_model)

        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embedding = PositionalEmbedding(d_model, max_seq_len, dropout)

        self.encoder = Encoder(d_model, num_heads, d_ff, num_layers, dropout, pre_ln=pre_ln)
        self.decoder = Decoder(d_model, num_heads, d_ff, num_layers, dropout, pre_ln=pre_ln)
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def mask(self, source, target):
        # source_mask: (B, 1, 1, M), target_mask: (B, 1, T, T)
        source_mask = (source != self.pad_idx).unsqueeze(1).unsqueeze(2)
        target_pad_mask = (target != self.pad_idx).unsqueeze(1).unsqueeze(2)
        seq_len = target.size(1)
        nopeak_mask = torch.tril(
            torch.ones((1, 1, seq_len, seq_len), device=target.device, dtype=torch.bool)
        )
        target_mask = target_pad_mask & nopeak_mask
        return source_mask, target_mask

    def encode(self, source, source_mask):
        x = self.pos_embedding(self.src_embedding(source) * self.scale)
        return self.encoder(x, source_mask=source_mask)

    def decode(self, target, encoder_out, source_mask, target_mask, return_attn=False):
        x = self.pos_embedding(self.tgt_embedding(target) * self.scale)
        if return_attn:
            dec_out, attn = self.decoder(
                x, encoder_out, source_mask=source_mask, target_mask=target_mask, return_attn=True
            )
            return self.output_proj(dec_out), attn
        dec_out = self.decoder(
            x, encoder_out, source_mask=source_mask, target_mask=target_mask, return_attn=False
        )
        return self.output_proj(dec_out)

    def forward(self, source, target, return_attn=False):
        source_mask, target_mask = self.mask(source, target)
        encoder_out = self.encode(source, source_mask)
        if return_attn:
            logits, attn = self.decode(target, encoder_out, source_mask, target_mask, return_attn=True)
            # Promedio sobre cabezas: (B, T, M)
            return logits, attn.mean(dim=1)
        return self.decode(target, encoder_out, source_mask, target_mask, return_attn=False)

    @torch.no_grad()
    def generate_greedy(self, source, sos_idx, eos_idx, max_len=64, return_attn=False):
        self.eval()
        batch_size = source.size(0)
        device = source.device

        source_mask = (source != self.pad_idx).unsqueeze(1).unsqueeze(2)
        encoder_out = self.encode(source, source_mask)

        ys = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        last_attn = None

        for _ in range(max_len):
            _, target_mask = self.mask(source, ys)
            if return_attn:
                logits, attn = self.decode(ys, encoder_out, source_mask, target_mask, return_attn=True)
                last_attn = attn
            else:
                logits = self.decode(ys, encoder_out, source_mask, target_mask, return_attn=False)

            next_token = logits[:, -1, :].argmax(dim=-1)
            next_token = torch.where(finished, torch.full_like(next_token, eos_idx), next_token)
            ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
            finished = finished | (next_token == eos_idx)
            if finished.all():
                break

        if return_attn:
            return ys, last_attn.mean(dim=1)
        return ys


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
