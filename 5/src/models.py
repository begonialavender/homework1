"""Models for multimodal sentiment analysis.

Two families live here:

1. ``FeatureFusion`` – lightweight heads trained on cached, frozen CLIP features.
   Used to compare fusion architectures cheaply and in a controlled way.
2. ``CAFCLIP`` – the full model: CLIP ViT-B/32 encoders (fine-tuned with LoRA)
   + bidirectional cross-modal attention + dynamic gated fusion + auxiliary
   unimodal heads.  Trained end-to-end on raw text/image pairs.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 3


class MLPExpert(nn.Module):
    """Modality expert: input LayerNorm + bottleneck MLP -> embedding + logits."""

    def __init__(self, in_dim=512, hidden=256, embed_dim=256, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, embed_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, NUM_CLASSES)

    def forward(self, x):
        h = self.norm(x)
        h = self.drop(F.gelu(self.fc1(h)))
        e = self.drop(F.gelu(self.fc2(h)))
        return e, self.head(e)


def _mlp_head(in_dim, hidden, out_dim=NUM_CLASSES, dropout=0.3):
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


class FeatureFusion(nn.Module):
    """Fusion heads operating on cached CLIP embeddings.

    fusion:
        'concat' – concatenate modality embeddings, MLP classifier
        'late'   – learnable weighted sum of unimodal logits
        'film'   – cross-modal feature-wise linear modulation + concat
        'gated'  – per-sample dynamic gate + multiplicative interaction (ours)
    """

    def __init__(self, fusion="gated", hidden=256, embed_dim=256, dropout=0.3, in_dim=512,
                 text_dim=None, image_dim=None):
        super().__init__()
        assert fusion in {"concat", "late", "film", "gated", "cgate"}
        self.fusion = fusion
        self.text_expert = MLPExpert(text_dim or in_dim, hidden, embed_dim, dropout)
        self.image_expert = MLPExpert(image_dim or in_dim, hidden, embed_dim, dropout)
        e = embed_dim
        if fusion == "concat":
            self.fuse = _mlp_head(2 * e, hidden, dropout=dropout)
        elif fusion == "late":
            self.logit_weights = nn.Parameter(torch.zeros(2))
        elif fusion == "film":
            self.film_t = nn.Linear(e, 2 * e)
            self.film_v = nn.Linear(e, 2 * e)
            self.fuse = _mlp_head(2 * e, hidden, dropout=dropout)
        elif fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(3 * e, e), nn.Sigmoid())
            self.fuse = _mlp_head(2 * e, hidden, dropout=dropout)
        elif fusion == "cgate":
            # confidence-aware adaptive late fusion: gate sees the two unimodal
            # probability distributions and decides how much to trust text
            self.gate = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, text, image, mod_dropout=0.0, keep_t=None, keep_v=None):
        e_t, logits_t = self.text_expert(text)
        e_v, logits_v = self.image_expert(image)

        if self.training and mod_dropout > 0.0 and keep_t is None:
            b = e_t.size(0)
            keep_t = (torch.rand(b, 1, device=e_t.device) >= mod_dropout).float()
            keep_v = (torch.rand(b, 1, device=e_v.device) >= mod_dropout).float()
            both_dropped = (keep_t + keep_v) == 0
            keep_t = torch.where(both_dropped, torch.ones_like(keep_t), keep_t)
        if keep_t is not None:
            e_t = e_t * keep_t
        if keep_v is not None:
            e_v = e_v * keep_v

        if self.fusion == "cgate":
            p_t = torch.softmax(logits_t.float(), dim=-1).detach()
            p_v = torch.softmax(logits_v.float(), dim=-1).detach()
            g_in = torch.cat([p_t, p_v, p_t * p_v, (p_t - p_v).abs()], dim=-1)
            g = torch.sigmoid(self.gate(g_in))  # [B,1], weight of text
            if keep_t is not None:
                g = g * keep_t + (1.0 - keep_t) * (1.0 - keep_v)
            p_fused = g * p_t + (1.0 - g) * p_v
            logits = torch.log(p_fused.clamp_min(1e-8))
            return {"logits": logits, "logits_t": logits_t, "logits_v": logits_v, "gate_vec": g}
        if self.fusion == "concat":
            logits = self.fuse(torch.cat([e_t, e_v], dim=-1))
        elif self.fusion == "late":
            w = torch.softmax(self.logit_weights, dim=0)
            logits = w[0] * logits_t + w[1] * logits_v
        elif self.fusion == "film":
            g_t, b_t = self.film_t(e_v).chunk(2, dim=-1)
            g_v, b_v = self.film_v(e_t).chunk(2, dim=-1)
            t_p = e_t * (1.0 + torch.tanh(g_t)) + b_t
            v_p = e_v * (1.0 + torch.tanh(g_v)) + b_v
            logits = self.fuse(torch.cat([t_p, v_p], dim=-1))
        else:  # gated
            inter = e_t * e_v
            g = self.gate(torch.cat([e_t, e_v, inter], dim=-1))
            z = g * e_t + (1.0 - g) * e_v
            logits = self.fuse(torch.cat([z, inter], dim=-1))
            return {"logits": logits, "logits_t": logits_t, "logits_v": logits_v, "gate_vec": g}
        return {"logits": logits, "logits_t": logits_t, "logits_v": logits_v}


# --------------------------------------------------------------------------
# Full fine-tuned model
# --------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Frozen nn.Linear + trainable low-rank update (LoRA)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        lora = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B)
        return self.base(x) + lora * self.scaling


def _inject_lora(module, targets, r, alpha, dropout):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, r, alpha, dropout))
        else:
            _inject_lora(child, targets, r, alpha, dropout)


def apply_lora(clip, r=8, alpha=16.0, dropout=0.05):
    """Freeze CLIP and add LoRA adapters to every attention/MLP projection."""
    for p in clip.parameters():
        p.requires_grad = False
    targets = {"q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"}
    _inject_lora(clip.text_model, targets, r, alpha, dropout)
    _inject_lora(clip.vision_model, targets, r, alpha, dropout)
    # the two projection heads are small and important: train them fully
    for p in clip.text_projection.parameters():
        p.requires_grad = True
    for p in clip.visual_projection.parameters():
        p.requires_grad = True
    return clip


class CrossModalAttention(nn.Module):
    """One bidirectional cross-attention layer between text tokens and image patches."""

    def __init__(self, dim=512, heads=8, dropout=0.1):
        super().__init__()
        self.t2v = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.v2t = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln_t = nn.LayerNorm(dim)
        self.ln_v = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, t_tokens, t_mask, v_tokens):
        att_t, _ = self.t2v(t_tokens, v_tokens, v_tokens, need_weights=False)
        t_out = self.ln_t(t_tokens + self.drop(att_t))
        att_v, _ = self.v2t(v_tokens[:, :1], t_tokens, t_tokens,
                            key_padding_mask=~t_mask, need_weights=False)
        v_out = self.ln_v(v_tokens[:, :1] + self.drop(att_v))
        return t_out, v_out


class CAFCLIP(nn.Module):
    """Cross-modal Attention Fusion for CLIP (CAF-CLIP).

    Text tokens and image patch tokens (both in CLIP's joint 512-d space) attend
    to each other.  A learned attention pool summarises text, then a per-dim
    dynamic gate fuses text and image vectors, plus a multiplicative
    interaction term.  Auxiliary unimodal heads and modality dropout make each
    modality usable on its own (needed for the unimodal ablations).
    """

    def __init__(self, clip, dim=512, heads=8, attn_dropout=0.1, dropout=0.3,
                 use_cross_attn=True, fusion="gated"):
        super().__init__()
        assert fusion in {"gated", "concat", "late"}
        self.clip = clip
        self.use_cross_attn = use_cross_attn
        self.fusion = fusion
        if use_cross_attn:
            self.cross = CrossModalAttention(dim, heads, attn_dropout)
        self.pool_score = nn.Linear(dim, 1)
        self.ln_t = nn.LayerNorm(dim)
        self.ln_v = nn.LayerNorm(dim)
        if fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.Sigmoid())
            self.classifier = _mlp_head(2 * dim, dim, dropout=dropout)
        elif fusion == "concat":
            self.classifier = _mlp_head(2 * dim, dim, dropout=dropout)
        else:  # late
            self.logit_weights = nn.Parameter(torch.zeros(2))
        self.cls_t = nn.Linear(dim, NUM_CLASSES)
        self.cls_v = nn.Linear(dim, NUM_CLASSES)

    def encode_text(self, input_ids, attention_mask):
        out = self.clip.text_model(input_ids=input_ids, attention_mask=attention_mask)
        t_tokens = self.clip.text_projection(out.last_hidden_state)
        return t_tokens, attention_mask.bool()

    def encode_image(self, pixel_values):
        out = self.clip.vision_model(pixel_values=pixel_values)
        return self.clip.visual_projection(out.last_hidden_state)

    def forward(self, input_ids, attention_mask, pixel_values,
                mod_dropout=0.0, keep_t=None, keep_v=None):
        t_tokens, t_mask = self.encode_text(input_ids, attention_mask)
        v_tokens = self.encode_image(pixel_values)

        if self.use_cross_attn:
            t_ctx, v_vec = self.cross(t_tokens, t_mask, v_tokens)
            v_vec = v_vec[:, 0]
        else:
            t_ctx, v_vec = t_tokens, v_tokens[:, 0]

        scores = self.pool_score(t_ctx).squeeze(-1)
        scores = scores.masked_fill(~t_mask, torch.finfo(scores.dtype).min)
        alpha = torch.softmax(scores.float(), dim=-1).to(t_ctx.dtype)
        t_vec = torch.bmm(alpha.unsqueeze(1), t_ctx).squeeze(1)
        t_vec = F.normalize(self.ln_t(t_vec), dim=-1)
        v_vec = F.normalize(self.ln_v(v_vec), dim=-1)

        if self.training and mod_dropout > 0.0 and keep_t is None:
            b = t_vec.size(0)
            keep_t = (torch.rand(b, 1, device=t_vec.device) >= mod_dropout).to(t_vec.dtype)
            keep_v = (torch.rand(b, 1, device=v_vec.device) >= mod_dropout).to(v_vec.dtype)
            both_dropped = (keep_t + keep_v) == 0
            keep_t = torch.where(both_dropped, torch.ones_like(keep_t), keep_t)
        logits_t = self.cls_t(t_vec)
        logits_v = self.cls_v(v_vec)
        if keep_t is not None:
            t_vec = t_vec * keep_t
        if keep_v is not None:
            v_vec = v_vec * keep_v

        inter = t_vec * v_vec
        if self.fusion == "gated":
            g = self.gate(torch.cat([t_vec, v_vec], dim=-1))
            z = g * t_vec + (1.0 - g) * v_vec
            logits = self.classifier(torch.cat([z, inter], dim=-1))
            gate_mean = g.mean().detach()
            gate_vec = g
        elif self.fusion == "concat":
            logits = self.classifier(torch.cat([t_vec, v_vec], dim=-1))
            gate_mean = torch.tensor(0.5)
            gate_vec = None
        else:
            w = torch.softmax(self.logit_weights, dim=0)
            lt, lv = logits_t, logits_v
            if keep_t is not None:
                lt = lt.masked_fill(keep_t == 0, -1e4)
                lv = lv.masked_fill(keep_v == 0, -1e4)
            logits = w[0] * lt + w[1] * lv
            gate_mean = w[0].detach().reshape(1)
            gate_vec = None
        return {"logits": logits, "logits_t": logits_t, "logits_v": logits_v,
                "gate": gate_mean, "gate_vec": gate_vec}
