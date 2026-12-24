"""End-to-end fine-tuning of CAF-CLIP with LoRA / frozen encoders / full tuning."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # avoid Windows kernel hub crash in transformers 5.x
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoProcessor, CLIPModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import (LABEL2ID, clean_text, image_path, make_split,  # noqa: E402
                      read_metadata, read_text)
from src.losses import build_class_weights, classification_loss, compute_metrics  # noqa: E402
from src.models import CAFCLIP, apply_lora  # noqa: E402


def build_transforms(image_processor, use_aug: bool):
    mean = image_processor.image_mean
    std = image_processor.image_std
    if use_aug:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class MultimodalDataset(Dataset):
    def __init__(self, df, root, tokenizer, transform, clean=False):
        self.guids = [int(g) for g in df["guid"]]
        self.labels = [LABEL2ID[t] for t in df["tag"]] if "tag" in df.columns and df["tag"].notna().all() else None
        self.root = root
        self.tokenizer = tokenizer
        self.transform = transform
        self.clean = clean

    def __len__(self):
        return len(self.guids)

    def __getitem__(self, i):
        g = self.guids[i]
        text = read_text(self.root, g)
        if self.clean:
            text = clean_text(text)
        img = Image.open(image_path(self.root, g)).convert("RGB")
        return {"guid": g, "text": text, "image": self.transform(img),
                "label": self.labels[i] if self.labels is not None else -1}


class Collate:
    """Top-level callable so DataLoader workers can pickle it on Windows."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        enc = self.tokenizer([b["text"] for b in batch], padding=True, truncation=True,
                             max_length=77, return_tensors="pt")
        enc["pixel_values"] = torch.stack([b["image"] for b in batch])
        enc["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        enc["guid"] = [b["guid"] for b in batch]
        return enc


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, tta=False, modality="both"):
    model.eval()
    logits_main, logits_t, logits_v, ys, guids = [], [], [], [], []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        pv = batch["pixel_values"].to(device)
        keep_t = keep_v = None
        if modality == "text":
            keep_t, keep_v = torch.ones(len(ids), 1, device=device), torch.zeros(len(ids), 1, device=device)
        elif modality == "image":
            keep_t, keep_v = torch.zeros(len(ids), 1, device=device), torch.ones(len(ids), 1, device=device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model(ids, mask, pv, keep_t=keep_t, keep_v=keep_v)
            logits = out["logits"].float()
            if tta:
                out_f = model(ids, mask, torch.flip(pv, dims=[-1]),
                              keep_t=keep_t, keep_v=keep_v)
                logits = 0.5 * (logits + out_f["logits"].float())
        logits_main.append(logits.cpu())
        logits_t.append(out["logits_t"].float().cpu())
        logits_v.append(out["logits_v"].float().cpu())
        ys.append(batch["label"])
        guids.extend(batch["guid"])
    logits_main = torch.cat(logits_main)
    ys = torch.cat(ys).numpy()
    pred = logits_main.argmax(dim=-1).numpy()
    metrics = compute_metrics(ys, pred)
    return {"metrics": metrics, "logits": logits_main.numpy(), "y": ys, "guids": guids,
            "logits_t": torch.cat(logits_t).numpy(), "logits_v": torch.cat(logits_v).numpy()}


def build_model(args, device):
    clip = CLIPModel.from_pretrained(args.model)
    if args.tuning == "lora":
        apply_lora(clip, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    elif args.tuning == "frozen":
        for p in clip.parameters():
            p.requires_grad = False
        for p in clip.text_projection.parameters():
            p.requires_grad = True
        for p in clip.visual_projection.parameters():
            p.requires_grad = True
    elif args.tuning == "full":
        for p in clip.parameters():
            p.requires_grad = True
    model = CAFCLIP(clip, dim=512, heads=args.heads, attn_dropout=args.attn_dropout,
                    dropout=args.dropout, use_cross_attn=not args.no_cross_attn,
                    fusion=args.fusion)
    return model


def train_one(args, seed, tr_df, va_df, test_df, tokenizer, image_processor, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16

    train_tf = build_transforms(image_processor, use_aug=args.aug)
    eval_tf = build_transforms(image_processor, use_aug=False)
    tr_ds = MultimodalDataset(tr_df, args.root, tokenizer, train_tf, clean=args.clean)
    va_ds = MultimodalDataset(va_df, args.root, tokenizer, eval_tf, clean=args.clean)
    collate = Collate(tokenizer)
    g = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                           collate_fn=collate, pin_memory=True, generator=g, drop_last=args.drop_last)
    va_loader = DataLoader(va_ds, batch_size=args.eval_batch_size, shuffle=False,
                           num_workers=args.num_workers, collate_fn=collate, pin_memory=True)

    model = build_model(args, device).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[seed {seed}] trainable {n_train/1e6:.2f}M / total {n_total/1e6:.2f}M")

    enc_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("clip.") and "projection" not in name:
            enc_params.append(p)
        else:
            head_params.append(p)
    param_groups = [
        {"params": enc_params, "lr": args.lr_enc, "weight_decay": args.wd_enc},
        {"params": head_params, "lr": args.lr_head, "weight_decay": args.wd},
    ]
    opt = torch.optim.AdamW(param_groups)
    steps_per_epoch = len(tr_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    cw = None
    if args.loss in {"wce", "wce_ls"}:
        cw = build_class_weights([LABEL2ID[t] for t in tr_df["tag"]]).to(device)

    log = []
    best = {"score": -1.0}
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, nb = 0.0, 0
        pbar = tqdm(tr_loader, desc=f"seed {seed} epoch {epoch}/{args.epochs}", ncols=100)
        for batch in pbar:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            pv = batch["pixel_values"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(ids, mask, pv, mod_dropout=args.mod_dropout)
                loss = classification_loss(out["logits"], y, args.loss, cw, args.label_smoothing)
                if args.aux_weight > 0:
                    lt = classification_loss(out["logits_t"], y, args.loss, cw, args.label_smoothing)
                    lv = classification_loss(out["logits_v"], y, args.loss, cw, args.label_smoothing)
                    loss = loss + args.aux_weight * (lt + lv)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for grp in param_groups for p in grp["params"]], args.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            nb += 1
            pbar.set_postfix(loss=f"{running / nb:.4f}")
        del pbar

        ev = evaluate(model, va_loader, device, amp_dtype, tta=False)
        m = ev["metrics"]
        log.append({"epoch": epoch, "train_loss": running / nb, "val_acc": m["acc"],
                    "val_macro_f1": m["macro_f1"], "elapsed": time.time() - t0})
        print(f"[seed {seed}] epoch {epoch}: loss {running / nb:.4f} | val acc {m['acc']:.4f} "
              f"| macro_f1 {m['macro_f1']:.4f} | {time.time() - t0:.0f}s")
        if m["macro_f1"] > best["score"]:
            best = {"score": m["macro_f1"], "epoch": epoch, "metrics": m,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                              if model.get_parameter(k).requires_grad}}

    # optional flip TTA on the best model (reload state)
    if best["epoch"] != args.epochs or args.epochs == 0:
        model.load_state_dict(best["state"], strict=False)
    if args.eval_tta:
        ev = evaluate(model, va_loader, device, amp_dtype, tta=True)
        best["metrics_tta"] = ev["metrics"]
        best["metrics"] = ev["metrics"]
        print(f"[seed {seed}] TTA: acc {ev['metrics']['acc']:.4f} | macro_f1 {ev['metrics']['macro_f1']:.4f}")

    # unimodal ablations of the trained fusion model (zero the other modality at fusion input)
    ablations = {}
    for modality in ("text", "image"):
        ev_m = evaluate(model, va_loader, device, amp_dtype, tta=args.eval_tta, modality=modality)
        ablations[modality] = ev_m["metrics"]
        print(f"[seed {seed}] only-{modality}: acc {ev_m['metrics']['acc']:.4f} "
              f"| macro_f1 {ev_m['metrics']['macro_f1']:.4f}")

    ckpt_path = None
    if args.ckpt_dir:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(args.ckpt_dir, f"{args.tag}_seed{seed}.pt")
        torch.save({"state": best["state"], "config": vars(args), "seed": seed,
                    "best_epoch": best["epoch"], "val_metrics": best["metrics"]}, ckpt_path)

    return {"seed": seed, "best_epoch": best["epoch"], "metrics": best["metrics"],
            "metrics_no_tta": log[best["epoch"] - 1], "ablation": ablations, "log": log,
            "ckpt": ckpt_path,
            "trainable_params": n_train, "total_params": n_total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--split", default="outputs/split.json")
    p.add_argument("--model", default="openai/clip-vit-base-patch32")
    p.add_argument("--tuning", choices=["lora", "frozen", "full"], default="lora")
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--attn-dropout", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--fusion", choices=["gated", "concat", "late"], default="gated")
    p.add_argument("--no-cross-attn", action="store_true")
    p.add_argument("--clean", action="store_true", help="clean tweets before tokenisation")
    p.add_argument("--aug", action="store_true", help="image augmentation during training")
    p.add_argument("--mod-dropout", type=float, default=0.1)
    p.add_argument("--aux-weight", type=float, default=0.3)
    p.add_argument("--loss", choices=["ce", "wce", "focal", "wce_ls"], default="ce")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--drop-last", action="store_true")
    p.add_argument("--lr-enc", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--wd-enc", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--precision", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--eval-tta", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--tag", default="cafclip")
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    train_df, test_df = read_metadata(args.root)
    tr_df, va_df = make_split(train_df, out_path=args.split)
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer, image_processor = processor.tokenizer, processor.image_processor

    t0 = time.time()
    runs = []
    for seed in args.seeds:
        runs.append(train_one(args, seed, tr_df, va_df, test_df, tokenizer, image_processor, device))

    accs = [r["metrics"]["acc"] for r in runs]
    mf1 = [r["metrics"]["macro_f1"] for r in runs]
    summary = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
               "macro_f1_mean": float(np.mean(mf1)), "macro_f1_std": float(np.std(mf1))}
    result = {"config": vars(args), "runs": runs, "summary": summary, "elapsed_sec": time.time() - t0}
    print(f"SUMMARY {args.tag}: acc {summary['acc_mean']:.4f}±{summary['acc_std']:.4f} | "
          f"macro_f1 {summary['macro_f1_mean']:.4f}±{summary['macro_f1_std']:.4f}")
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
