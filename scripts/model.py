"""Stella model: FastTS-HD sensor tower -> MLP projector -> pretrained causal language model.

A sensor window [B, T, C] is encoded into 16 sensor tokens, projected to the LLM embedding size and
prepended to the embeddings of "<prompt> <label>". The window is classified by scoring the text of
every activity label with the LLM (inference.py).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ---------------------------------------------------------------------------
# FastTS-HD sensor tower (1-D adaptation of FastVLM's FastViTHD encoder)
#   stem (T -> T/4) -> 3 RepMixer stages (T/8, T/16, T/32) -> self-attention
#   -> stage-2, stage-3 and attention features resampled to N tokens and fused
# ---------------------------------------------------------------------------

class DWConv1d(nn.Module):
    def __init__(self, channels, kernel, stride=1):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel, stride=stride, padding=(kernel - 1) // 2, groups=channels, bias=False)

    def forward(self, x):
        return self.conv(x)


class PWConv1d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        return self.conv(x)


class ConvFFN1D(nn.Module):
    def __init__(self, dim, expansion=4.0, kernel=7, dropout=0.0):
        super().__init__()
        hidden = int(dim * expansion)
        self.pw1 = PWConv1d(dim, hidden)
        self.dw = DWConv1d(hidden, kernel)
        self.pw2 = PWConv1d(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.pw2(self.drop(F.gelu(self.dw(F.gelu(self.pw1(x))))))


class RepMixerBlock1D(nn.Module):
    def __init__(self, dim, kernel=7, ffn_exp=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.mix = DWConv1d(dim, kernel)
        self.norm2 = nn.GroupNorm(1, dim)
        self.ffn = ConvFFN1D(dim, ffn_exp, kernel, dropout)

    def forward(self, x):
        x = x + self.mix(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class PatchEmbed1D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel=7, stride=2):
        super().__init__()
        self.dw = DWConv1d(in_dim, kernel, stride)
        self.pw = PWConv1d(in_dim, out_dim)
        self.norm = nn.GroupNorm(1, out_dim)

    def forward(self, x):
        return F.gelu(self.norm(self.pw(self.dw(x))))


class MHSA1D(nn.Module):
    """Pre-norm transformer block on [B, L, D]."""

    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.h, self.dh = num_heads, dim // num_heads
        self.scale = self.dh ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4, bias=False), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim, bias=False), nn.Dropout(dropout),
        )

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        attn = self.drop((q @ k.transpose(-2, -1) * self.scale).softmax(dim=-1))
        x = x + self.drop(self.proj((attn @ v).transpose(1, 2).reshape(B, L, D)))
        return x + self.mlp(self.norm2(x))


class PoolToN(nn.Module):
    """Resample [B, D, L] to [B, D, N]."""

    def __init__(self, dim, kernel=3):
        super().__init__()
        self.dw = DWConv1d(dim, kernel)
        self.norm = nn.GroupNorm(1, dim)

    def forward(self, x, N):
        if x.shape[-1] == N:
            return x
        return F.interpolate(F.gelu(self.norm(self.dw(x))), size=N, mode="linear", align_corners=False)


class FastTSHDTower(nn.Module):
    """[B, T, C] -> [B, target_tokens, dims[2]]. For T=200 the lengths are 50 -> 25 -> 13 -> 7."""

    def __init__(self, in_channels, target_tokens=16, stem_dim=96, dims=(192, 384, 768), depths=(2, 6, 12),
                 attn_depth=2, num_heads=8, dropout=0.1):
        super().__init__()
        self.target_tokens = target_tokens
        d1, d2, d3 = dims
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, 9, stride=2, padding=4, groups=in_channels, bias=False),
            nn.Conv1d(in_channels, stem_dim, 1, bias=False), nn.GroupNorm(1, stem_dim), nn.GELU(),
            nn.Conv1d(stem_dim, stem_dim, 9, stride=2, padding=4, groups=stem_dim, bias=False),
            nn.Conv1d(stem_dim, stem_dim, 1, bias=False), nn.GroupNorm(1, stem_dim), nn.GELU(),
        )
        self.pe1 = PatchEmbed1D(stem_dim, d1)
        self.s1 = nn.Sequential(*[RepMixerBlock1D(d1, dropout=dropout) for _ in range(depths[0])])
        self.pe2 = PatchEmbed1D(d1, d2)
        self.s2 = nn.Sequential(*[RepMixerBlock1D(d2, dropout=dropout) for _ in range(depths[1])])
        self.pe3 = PatchEmbed1D(d2, d3)
        self.s3 = nn.Sequential(*[RepMixerBlock1D(d3, dropout=dropout) for _ in range(depths[2])])
        self.attn = nn.Sequential(*[MHSA1D(d3, num_heads, dropout) for _ in range(attn_depth)])
        self.pool2, self.pool3, self.pool4 = PoolToN(d2), PoolToN(d3), PoolToN(d3)
        self.fuse = nn.Sequential(nn.Linear(d2 + 2 * d3, d3, bias=False), nn.LayerNorm(d3))
        self.hidden_size = d3

    def forward(self, x):
        h2 = self.s2(self.pe2(self.s1(self.pe1(self.stem(x.transpose(1, 2))))))  # [B, d2, T/16]
        h3 = self.s3(self.pe3(h2))                                                 # [B, d3, T/32]
        h4 = self.attn(h3.transpose(1, 2)).transpose(1, 2)                         # [B, d3, T/32]
        N = self.target_tokens
        tokens = torch.cat([self.pool2(h2, N), self.pool3(h3, N), self.pool4(h4, N)], dim=1)
        return self.fuse(tokens.transpose(1, 2))                                   # [B, N, d3]


# ---------------------------------------------------------------------------
# Projector and LLM wrapper
# ---------------------------------------------------------------------------

class MLPProjector(nn.Module):
    """LLaVA-style 2-layer MLP: tower width -> LLM hidden size."""

    def __init__(self, in_dim, out_dim, hidden_mult=4.0, dropout=0.0):
        super().__init__()
        hidden = int(in_dim * hidden_mult)
        self.net = nn.Sequential(nn.Linear(in_dim, hidden, bias=False), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim, bias=False))

    def forward(self, x):
        return self.net(x)


class StellaModel(nn.Module):
    """Sensor tokens as a soft prefix of a decoder-only LLM: [sensor tokens | prompt | label]."""

    def __init__(self, tower, projector, llm):
        super().__init__()
        self.tower, self.projector, self.llm = tower, projector, llm

    @property
    def num_sensor_tokens(self):
        return self.tower.target_tokens

    def encode(self, sensor_x):
        """[B, T, C] -> sensor token embeddings [B, N, D_llm]."""
        return self.projector(self.tower(sensor_x))

    def lm_logits(self, sensor_emb, input_ids, attention_mask):
        """LLM logits [B, N + S, V] for [sensor_emb, embed(input_ids)]."""
        embed = self.llm.get_input_embeddings()
        text_emb = embed(input_ids.to(embed.weight.device))
        sensor_emb = sensor_emb.to(device=text_emb.device, dtype=text_emb.dtype)
        attention_mask = attention_mask.to(text_emb.device)
        out = self.llm(
            inputs_embeds=torch.cat([sensor_emb, text_emb], dim=1),
            attention_mask=torch.cat([attention_mask.new_ones(sensor_emb.shape[:2]), attention_mask], dim=1),
            use_cache=False,
        )
        return out.logits

    def forward(self, sensor_x, input_ids, attention_mask):
        return self.lm_logits(self.encode(sensor_x), input_ids, attention_mask)


def load_tokenizer(llm_name, hf_token=None):
    tokenizer = AutoTokenizer.from_pretrained(llm_name, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # label masking assumes right padding
    return tokenizer


def build_model(in_channels, cfg, device, hf_token=None):
    """Fresh tower + projector on a pretrained LLM, moved to device.

    cfg keys: llm_name, llm_dtype, load_in_4bit, dropout, freeze_llm, freeze_tower.
    """
    tower = FastTSHDTower(in_channels, target_tokens=16, dims=(96, 192, 384), depths=(2, 4, 6), dropout=cfg["dropout"])
    llm_hidden = AutoConfig.from_pretrained(cfg["llm_name"], token=hf_token).get_text_config().hidden_size
    projector = MLPProjector(tower.hidden_size, llm_hidden, dropout=cfg["dropout"])

    if cfg["load_in_4bit"]:  # needs bitsandbytes; the whole LLM is kept on one GPU
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16)
        llm = AutoModelForCausalLM.from_pretrained(cfg["llm_name"], token=hf_token, quantization_config=quant,
                                                   device_map={"": torch.device(device).index or 0})
    else:
        dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16, "auto": "auto"}[cfg["llm_dtype"]]
        llm = AutoModelForCausalLM.from_pretrained(cfg["llm_name"], token=hf_token, dtype=dtype).to(device)

    if cfg["freeze_llm"]:
        llm.requires_grad_(False)
    if cfg["freeze_tower"]:
        tower.requires_grad_(False)
    return StellaModel(tower.to(device), projector.to(device), llm)
