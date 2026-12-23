"""Training-only losses that read the model's insides: where the trigger word's attention lands, and what the face's
tokens represent. Neither changes what is saved: the LoRA file is the same kind of file, and the identity
alignment's small projector is thrown away.

  * attention localization (attn_localize): in a few attention layers, every image token's attention over the text
    is read (softmax over the text tokens only, averaged over heads) and the share of it that goes to the trigger
    word's tokens is taken as a map over the image. Normalized to sum 1, the loss is the part of that map outside
    the subject (the person mask and face box the region maps already hold): 1 - share inside. It ties the identity
    to the trigger and keeps the trigger's attention off the background and off other people, the kind of
    positional supervision MultiCrafter (2025) used on FLUX's attention to stop attributes leaking between subjects.
    In LoRA Isolation's side-by-side pairs (the subject next to a generated stranger) the subject's panel is the
    region, so the trigger's attention on the stranger counts against it: MultiCrafter's case of two subjects in one
    picture. MOSS-Image and Krea 2 read it in their joint attention; FIBO 2.0 condenses the caption into Perceiver "gist"
    tokens, so there it is read in the cross-attention of its injection blocks, which see the caption token by
    token.
  * identity feature alignment (id_align): after one block, the image tokens inside the face box are averaged and a
    small MLP maps them onto the training photo's own ArcFace embedding (1 - cosine). It is REPA's representation
    alignment (Yu et al. 2024, aligning a diffusion transformer's hidden states to a frozen encoder's features)
    pointed at identity: it gives identity feedback at every noise level, where the experimental identity loss
    (id_loss_weight) needs a nearly clean prediction and a VAE decode. Untested idea: race it.
  * body alignment (body_align): the same for the build. The image tokens of the person outside the face box (the
    region maps' person mask) are averaged and a second MLP maps them onto the photo's DINOv2 body-window embedding,
    the one the body probe scores with (the neck to mid-thigh, upright, cut out on grey). Photos without a usable
    window (a close-up, a waist-up shot) or without a person mask are left out.

Taps carry the side outputs. The trainer arms them for a batch with the trigger token positions of each sample,
the model records on its main forward, recording stops before any other forward, and they are disarmed after the
backward. A checkpointed block recomputes its forward in the backward and must save the same tensors, so armed taps
keep computing (without recording) until then, except in a forward without gradients (the prior pass), which saves
nothing; the gradient through a recorded attention map then reaches the
block like any other (checked against an unchecked block).
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

log = logging.getLogger("rulztrainer")

FACE_EMB_DIM = 512  # ArcFace (InsightFace buffalo_l w600k_r50)
BODY_EMB_DIM = 768  # DINOv2-base's CLS token (bodysim.APPEARANCE_MODEL)


class Taps:
    """One model's side outputs for a batch: the image tokens' hidden states after `hidden_layers`, and in
    `attn_layers` the share of each image token's text attention that goes to the trigger tokens."""

    def __init__(self, hidden_layers=(), attn_layers=()):
        self.hidden_layers = frozenset(int(i) for i in hidden_layers)
        self.attn_layers = frozenset(int(i) for i in attn_layers)
        self.armed = False
        self.recording = False
        self.attn_on = False  # read the attention this batch (fixed from begin() to end(): the recompute matches)
        self.positions: list[list[int]] = []  # per sample: its trigger tokens' indices in its text
        self.layout: dict | None = None  # set by the model per forward (see set_layout)
        self.hidden: dict[int, dict[int, torch.Tensor]] = {}  # layer -> sample -> [n_img, dim]
        self.attn: dict[int, dict[int, torch.Tensor]] = {}  # layer -> sample -> [n_img]

    def begin(self, positions: list[list[int]], attention: bool = True) -> None:
        self.positions = [list(p) for p in positions]
        self.hidden, self.attn = {}, {}
        self.attn_on = bool(attention and self.attn_layers)
        self.armed = self.recording = True

    def stop(self) -> None:
        """Keep computing (a checkpointed block's recompute must match) but record nothing more."""
        self.recording = False

    def end(self) -> None:
        self.armed = self.recording = self.attn_on = False
        self.positions, self.hidden, self.attn, self.layout = [], {}, {}, None

    def set_layout(self, sample: int, img: tuple[int, int], txt: tuple[int, int], txt_mask=None) -> None:
        """Where this forward's tokens are: the first batch sample it holds, the image tokens (start, count) in the
        query sequence, the text tokens (start, count; count -1: to the end) in the key sequence and their [B, count]
        validity mask. A block's recompute in the backward may run under a later forward's layout, so what the tap
        computes depends only on the parts that are the same for every sample of the batch."""
        self.layout = {"sample": int(sample), "img": img, "txt": txt, "mask": txt_mask}

    def record_hidden(self, layer: int, img_tokens: torch.Tensor) -> None:
        """img_tokens [B, n_img, dim] after block `layer`."""
        if not (self.armed and self.recording and layer in self.hidden_layers and self.layout is not None):
            return
        first = self.layout["sample"]
        for j in range(img_tokens.shape[0]):
            self.hidden.setdefault(layer, {})[first + j] = img_tokens[j]


class AttnTap:
    """Installed on an attention module as `_rz_tap`: called with its rotated q [B, H, Lq, d] and k [B, H, Lk, d]
    (heads already matched) before the attention runs; records each image token's attention over the text."""

    def __init__(self, taps: Taps, layer: int):
        self.taps, self.layer = taps, int(layer)

    def __call__(self, q: torch.Tensor, k: torch.Tensor) -> None:
        t = self.taps
        if not (t.armed and t.attn_on) or t.layout is None:
            return
        if not t.recording and not torch.is_grad_enabled():
            return  # a no-grad forward after the main one (the prior pass): nothing to record, nothing to recompute
        lay = t.layout
        (i0, n_img), (t0, n_txt) = lay["img"], lay["txt"]
        if n_txt < 0:
            n_txt = k.shape[2] - t0
        probs = text_attention(q[:, :, i0:i0 + n_img], k[:, :, t0:t0 + n_txt], lay["mask"])
        if t.recording:
            for j in range(q.shape[0]):
                t.attn.setdefault(self.layer, {})[lay["sample"] + j] = probs[j]


# fp32 logits per chunk of heads in text_attention (32 MB): at 1 MP (4096 image tokens, ~300 text tokens) about
# 7 of 24-48 heads at a time instead of all of them, 100-400 MB of logits and softmax per tapped layer
ATTN_CHUNK_ELEMENTS = 1 << 23


def _head_probs(q_img: torch.Tensor, k_txt: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """The softmax over the text tokens of a chunk of heads, summed over them: [B, n_img, n_txt]."""
    logits = torch.matmul(q_img, k_txt.transpose(-1, -2)).float() * (q_img.shape[-1] ** -0.5)  # [B, h, n_img, n_txt]
    if mask is not None:
        logits = logits.masked_fill(~mask[:, None, None, :], float("-inf"))
    return logits.softmax(-1).sum(1)


def text_attention(q_img: torch.Tensor, k_txt: torch.Tensor, mask: torch.Tensor | None = None,
                   chunk_elements: int | None = None) -> torch.Tensor:
    """[B, n_img, n_txt]: each image token's attention over the text tokens (softmax over those alone, the invalid
    ones masked), averaged over heads. The heads go in chunks of about chunk_elements logits, so only the
    [B, n_img, n_txt] sum outlives a chunk; with gradients each chunk is checkpointed (its softmax is recomputed in
    the backward instead of saved), the same gradient as the whole [B, H, n_img, n_txt] at once."""
    b, heads, n_img, _ = q_img.shape
    n_txt = k_txt.shape[2]
    if mask is not None:
        mask = mask.to(q_img.device, torch.bool)
    step = max(1, int(chunk_elements or ATTN_CHUNK_ELEMENTS) // max(1, b * n_img * n_txt))
    grad = torch.is_grad_enabled() and (q_img.requires_grad or k_txt.requires_grad)
    total = None
    for s in range(0, heads, step):
        qc, kc = q_img[:, s:s + step], k_txt[:, s:s + step]
        if grad and step < heads:
            part = checkpoint(_head_probs, qc, kc, mask, use_reentrant=False)
        else:
            part = _head_probs(qc, kc, mask)
        total = part if total is None else total + part
    return total / heads


def attention_module(block: nn.Module) -> nn.Module | None:
    """The module whose `_rz_tap` a block calls: FIBO 2.0's cross-attention (None outside its injection blocks),
    Krea 2's attention, MOSS-Image's block itself."""
    if hasattr(block, "cross_attention"):
        return block.cross_attention
    if hasattr(block, "attn"):
        return block.attn
    return block


def model_dim(model: nn.Module) -> int:
    """The transformer's hidden size (the width of the image tokens' states)."""
    block = model.layers[0]
    for name in ("proj.q", "attn.to_q", "attention.to_q", "q_proj",  # q_proj: FLUX 3 Klein (BFL's names)
                 "img_attn.proj",  # FLUX.2 Klein: its first blocks are double, qkv is fused
                 "attention.qkv",  # Ideogram 4: fused, in = the width
                 "attn.qkv_proj",  # MiniMax H3: fused too
                 "self_attn.q_proj"):  # Anima: the self-attention's q (its cross-attention reads the 1024-wide text)
        try:
            return int(block.get_submodule(name).in_features)
        except AttributeError:
            continue
    raise ValueError("cannot tell the model's hidden size for identity alignment")


def subject_mask(rm) -> torch.Tensor | None:
    """The subject's cells [h * w] (1 = face or person) from a region map, or None when it has neither."""
    if rm is None or not (rm.face_cells or rm.has_person):
        return None
    return (~rm.prior).flatten().float()


def panel_mask(side: str, h: int, w: int) -> torch.Tensor | None:
    """The subject's cells [h * w] in a LoRA Isolation pair (two square panels side by side): its half of the
    picture, the middle column of an odd width left out; None when it is not a pair."""
    if side not in ("left", "right"):
        return None
    m = torch.zeros(h, w)
    half = w // 2
    if side == "left":
        m[:, :half] = 1.0
    else:
        m[:, w - half:] = 1.0
    return m.flatten()


def localization_loss(taps: Taps, regions, masks: list | None = None) -> tuple[torch.Tensor | None, int]:
    """1 - the share of the trigger's attention map (normalized to sum 1 over the image) that lies on the subject,
    averaged over the tapped layers and the samples that have a subject and a trigger. masks: per sample, a subject
    mask [h * w] that replaces the region map's (a LoRA Isolation pair: the subject's panel, so attention on the
    stranger beside it is leakage). Returns (loss, samples)."""
    terms, samples = [], set()
    for per in taps.attn.values():
        for b, probs in per.items():
            pos = [p for p in (taps.positions[b] if b < len(taps.positions) else []) if 0 <= p < probs.shape[-1]]
            mask = masks[b] if masks is not None and b < len(masks) and masks[b] is not None else (
                subject_mask(regions.meta[b]) if b < len(regions.meta) else None)
            if not pos or mask is None or mask.numel() != probs.shape[0]:
                continue
            share = probs[:, pos].sum(-1)  # each image token's attention to the trigger
            p = share / share.sum().clamp_min(1e-8)
            terms.append(1.0 - (p * mask.to(p.device)).sum())
            samples.add(b)
    if not terms:
        return None, 0
    return torch.stack(terms).mean(), len(samples)


class IdAligner(nn.Module):
    """An alignment projector: the mean state of a region's tokens [dim] -> an embedding space. region "face": the face
    box -> ArcFace [512]; "body": the person outside the face box -> the DINOv2 body window [768]. Training-only."""

    def __init__(self, dim: int, hidden: int = 1024, out: int = FACE_EMB_DIM, region: str = "face"):
        super().__init__()
        self.region = region
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, out))

    def _tokens(self, h: torch.Tensor, rm, hh: int, ww: int) -> torch.Tensor | None:
        """The region's token states [n, dim] of one sample, or None when it has none."""
        if self.region == "face":
            if rm.face_cells is None:
                return None
            cx0, cy0, cx1, cy1 = rm.face_cells
            return h.reshape(hh, ww, -1)[cy0:cy1, cx0:cx1].reshape(-1, h.shape[-1])
        if not rm.has_person:
            return None
        person = (~rm.prior).reshape(hh, ww).clone()
        if rm.face_cells is not None:
            cx0, cy0, cx1, cy1 = rm.face_cells
            person[cy0:cy1, cx0:cx1] = False
        return h[person.flatten().to(h.device)]

    def loss(self, taps: Taps, layer: int, regions, targets: list) -> tuple[torch.Tensor | None, int]:
        """1 - cosine between the projected mean of each sample's region tokens and its photo's embedding, over the
        samples that have the region and an embedding. Returns (loss, samples)."""
        per = taps.hidden.get(layer, {})
        dev = next(self.parameters()).device
        terms = []
        for b, h in per.items():
            rm = regions.meta[b] if b < len(regions.meta) else None
            target = targets[b] if b < len(targets) else None
            if rm is None or target is None:
                continue
            hh, ww = regions.prior.shape[-2:]
            if h.shape[0] != hh * ww:
                continue
            tokens = self._tokens(h, rm, hh, ww)
            if tokens is None or tokens.shape[0] == 0:
                continue
            z = self.net(tokens.float().mean(0).to(dev))
            terms.append(1.0 - F.cosine_similarity(z, target.to(dev, torch.float32), dim=0))
        if not terms:
            return None, 0
        return torch.stack(terms).mean(), len(terms)


class Aligners(nn.Module):
    """The run's alignment projectors (one AdamW trains them all): face (id_align), body (body_align)."""

    def __init__(self, dim: int, face: bool, body: bool):
        super().__init__()
        self.face = IdAligner(dim, out=FACE_EMB_DIM, region="face") if face else None
        self.body = IdAligner(dim, out=BODY_EMB_DIM, region="body") if body else None


def auto_attn_layers(arch: str, n_layers: int, injection_layers=()) -> list[int]:
    """The default attention layers: FIBO 2.0's injection blocks (where it reads the caption token by token); for
    the joint-attention models two blocks at a third and at half the depth, where the layout of a picture forms."""
    if arch == "fibo2":
        return sorted(int(i) for i in injection_layers)
    return sorted({max(0, n_layers // 3), max(0, n_layers // 2)})


def auto_hidden_layer(n_layers: int) -> int:
    """The default block for identity alignment: a third of the depth (REPA aligned early-middle blocks)."""
    return max(0, n_layers // 3)


def parse_layers(spec: str, n_layers: int) -> list[int] | None:
    """"" -> None (auto); "10,21" -> [10, 21] (each within the model)."""
    spec = (spec or "").strip()
    if not spec:
        return None
    out = sorted({int(s) for s in spec.replace(";", ",").split(",") if s.strip()})
    bad = [i for i in out if not 0 <= i < n_layers]
    if bad:
        raise ValueError(f"attention layers {bad} are outside the model's {n_layers} blocks (0-{n_layers - 1})")
    return out


def token_positions(text: str, offsets: list, triggers: list[str], drop: int = 0) -> list[int]:
    """Indices (minus `drop` dropped leading tokens) of the tokens whose character span overlaps an occurrence of any
    trigger in `text` (offsets: the tokenizer's (start, end) per token)."""
    spans = []
    def lower(s: str) -> str:  # of the same length (one letter can lower to two): the offsets are `text`'s
        # letter by letter: a capital sigma at a word's end lowers to the common form, so the final form does too
        return "".join(c.lower() if len(c.lower()) == 1 else c for c in s).replace("\u03c2", "\u03c3")

    low = lower(text)
    for trig in {t.strip() for t in triggers if t and t.strip()}:
        start = low.find(lower(trig))
        while start >= 0:
            spans.append((start, start + len(trig)))
            start = low.find(lower(trig), start + 1)
    out = []
    for i, (a, b) in enumerate(offsets):
        if b > a and any(a < e and b > s for s, e in spans) and i >= drop:
            out.append(i - drop)
    return out
