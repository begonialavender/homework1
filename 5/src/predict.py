"""Predict test labels with one or more fine-tuned CAF-CLIP checkpoints (ensemble)."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # avoid Windows kernel hub crash in transformers 5.x
from torch.utils.data import DataLoader
from transformers import AutoProcessor, CLIPModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import ID2LABEL, make_split, read_metadata  # noqa: E402
from src.finetune import Collate, MultimodalDataset, build_transforms  # noqa: E402
from src.losses import compute_metrics  # noqa: E402
from src.models import CAFCLIP, apply_lora  # noqa: E402


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    clip = CLIPModel.from_pretrained(cfg["model"])
    if cfg["tuning"] == "lora":
        apply_lora(clip, r=cfg["lora_r"], alpha=cfg["lora_alpha"], dropout=cfg["lora_dropout"])
    model = CAFCLIP(clip, dim=512, heads=cfg["heads"], attn_dropout=cfg["attn_dropout"],
                    dropout=cfg["dropout"], use_cross_attn=not cfg["no_cross_attn"],
                    fusion=cfg["fusion"])
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    unexpected = [k for k in unexpected if "lora" in k or "projection" in k or "cls_" in k]
    if unexpected:
        print("warning: unexpected keys", unexpected[:5])
    return model.to(device).eval(), cfg


@torch.no_grad()
def predict_ckpt(model, cfg, df, args, device, image_processor, tokenizer):
    tf = build_transforms(image_processor, use_aug=False)
    ds = MultimodalDataset(df, args.root, tokenizer, tf, clean=cfg.get("clean", False))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=Collate(tokenizer))
    probs, probs_t, probs_v, gates, guids = [], [], [], [], []
    amp_dtype = torch.bfloat16 if cfg.get("precision") == "bf16" else torch.float16
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        pv = batch["pixel_values"].to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model(ids, mask, pv)
            logits = out["logits"].float()
            if args.tta:
                out_f = model(ids, mask, torch.flip(pv, dims=[-1]))
                logits = 0.5 * (logits + out_f["logits"].float())
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        probs_t.append(torch.softmax(out["logits_t"].float(), dim=-1).cpu().numpy())
        probs_v.append(torch.softmax(out["logits_v"].float(), dim=-1).cpu().numpy())
        if out.get("gate_vec") is not None:
            gates.append(out["gate_vec"].float().mean(dim=-1).cpu().numpy())
        guids.extend(batch["guid"])
    return {"guids": guids, "probs": np.concatenate(probs),
            "probs_t": np.concatenate(probs_t), "probs_v": np.concatenate(probs_v),
            "gate": np.concatenate(gates) if gates else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--split", default="outputs/split.json")
    p.add_argument("--mode", choices=["test", "val"], default="test")
    p.add_argument("--out-pred", default="outputs/test_predictions.txt")
    p.add_argument("--out-npz", default="outputs/results/test_probs.npz")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    train_df, test_df = read_metadata(args.root)
    if args.mode == "val":
        _, df = make_split(train_df, out_path=args.split)
    else:
        df = test_df[["guid"]].reset_index(drop=True)

    all_probs = []
    first = None
    for i, ckpt in enumerate(args.ckpts):
        model, cfg = load_model(ckpt, device)
        processor = AutoProcessor.from_pretrained(cfg["model"])
        r = predict_ckpt(model, cfg, df, args, device, processor.image_processor, processor.tokenizer)
        assert list(r["guids"]) == [int(g) for g in df["guid"]]
        all_probs.append(r["probs"])
        if first is None:
            first = r
        print(f"loaded {ckpt}: cfg clean={cfg.get('clean')} fusion={cfg.get('fusion')}")
    probs = np.mean(all_probs, axis=0)
    pred_ids = probs.argmax(axis=-1)
    guids = list(df["guid"])

    if args.out_npz:
        os.makedirs(os.path.dirname(args.out_npz), exist_ok=True)
        payload = {"guids": np.array([int(g) for g in guids]), "probs": probs,
                   "probs_t": first["probs_t"], "probs_v": first["probs_v"]}
        if first["gate"] is not None:
            payload["gate"] = first["gate"]
        if args.mode == "val":
            payload["y"] = np.array([{"negative": 0, "neutral": 1, "positive": 2}[t] for t in df["tag"]])
        np.savez(args.out_npz, **payload)

    if args.mode == "val":
        y = payload["y"]
        m = compute_metrics(y, pred_ids)
        print(f"VAL acc {m['acc']:.4f} | macro_f1 {m['macro_f1']:.4f} | weighted_f1 {m['weighted_f1']:.4f}")
        print("confusion", m["confusion_matrix"])
    else:
        os.makedirs(os.path.dirname(args.out_pred), exist_ok=True)
        with open(args.out_pred, "w", encoding="utf-8", newline="\n") as f:
            f.write("guid,tag\n")
            for g, pid in zip(guids, pred_ids):
                f.write(f"{int(g)},{ID2LABEL[int(pid)]}\n")
        counts = pd.Series([ID2LABEL[int(p)] for p in pred_ids]).value_counts().to_dict()
        print("wrote", args.out_pred, "label distribution", counts)


if __name__ == "__main__":
    main()
