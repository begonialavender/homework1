"""Train and evaluate lightweight fusion heads on cached frozen CLIP features.

Every architecture sees exactly the same features, split, loss and optimizer
settings, so differences can be attributed to the fusion design only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import LABEL2ID, make_split  # noqa: E402
from src.losses import build_class_weights, classification_loss, compute_metrics  # noqa: E402
from src.models import FeatureFusion  # noqa: E402


def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load_feature_arrays(npz_path, flip=False, extra_text=None, extra_key="meanpool"):
    d = np.load(npz_path, allow_pickle=True)
    guids = [int(g) for g in d["guids"]]
    text = l2norm(d["text"].astype(np.float32))
    img = l2norm(d["image"].astype(np.float32))
    if flip and d["image_flip"].size > 0:
        img = l2norm(l2norm(img) + l2norm(d["image_flip"].astype(np.float32)))
    if extra_text:
        e = np.load(extra_text, allow_pickle=True)
        e_idx = {int(g): i for i, g in enumerate(e["guids"])}
        rows = [e_idx[g] for g in guids]
        extra = l2norm(e[extra_key][rows].astype(np.float32))
        text = np.concatenate([text, extra], axis=1)
    return {g: i for i, g in enumerate(guids)}, text, img


@torch.no_grad()
def predict_probs(model, text, image, modality, keep_t=None, keep_v=None):
    model.eval()
    out = model(text, image, keep_t=keep_t, keep_v=keep_v)
    if modality == "text":
        logits = out["logits_t"]
    elif modality == "image":
        logits = out["logits_v"]
    else:
        logits = out["logits"]
    return torch.softmax(logits.float(), dim=-1)


def train_one_seed(args, seed, idx_map, text, image, tr_df, va_df, device, class_weights):
    torch.manual_seed(seed)
    np.random.seed(seed)
    fusion = "concat" if args.modality != "both" else args.fusion
    model = FeatureFusion(fusion=fusion, hidden=args.hidden, embed_dim=args.embed_dim,
                          dropout=args.dropout, text_dim=text.shape[1],
                          image_dim=image.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    def gather(df):
        ids = np.array([idx_map[int(g)] for g in df["guid"]])
        y = np.array([LABEL2ID[t] for t in df["tag"]])
        return (torch.tensor(text[ids], device=device), torch.tensor(image[ids], device=device),
                torch.tensor(y, device=device), y)

    tr_t, tr_v, tr_y, y_tr = gather(tr_df)
    va_t, va_v, va_y, y_va = gather(va_df)
    cw = class_weights.to(device) if class_weights is not None else None

    best = {"score": -1.0}
    n = len(tr_y)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, args.batch_size):
            b = perm[i:i + args.batch_size]
            out = model(tr_t[b], tr_v[b], mod_dropout=args.mod_dropout)
            if args.modality == "text":
                logits = out["logits_t"]
                loss = classification_loss(logits, tr_y[b], args.loss, cw, args.label_smoothing)
            elif args.modality == "image":
                logits = out["logits_v"]
                loss = classification_loss(logits, tr_y[b], args.loss, cw, args.label_smoothing)
            else:
                loss = classification_loss(out["logits"], tr_y[b], args.loss, cw, args.label_smoothing)
                if args.aux_weight > 0:
                    aux_t = classification_loss(out["logits_t"], tr_y[b], args.loss, cw, args.label_smoothing)
                    aux_v = classification_loss(out["logits_v"], tr_y[b], args.loss, cw, args.label_smoothing)
                    loss = loss + args.aux_weight * (aux_t + aux_v)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            out = model(va_t, va_v)
            if args.modality == "text":
                logits = out["logits_t"]
            elif args.modality == "image":
                logits = out["logits_v"]
            else:
                logits = out["logits"]
            pred = logits.argmax(dim=-1).cpu().numpy()
        m = compute_metrics(y_va, pred)
        score = m["acc"] if args.select == "acc" else m["macro_f1"]
        if score > best["score"]:
            best = {"score": score, "epoch": epoch, "metrics": m,
                    "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "logits": logits.float().cpu().numpy()}
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--features", default="outputs/features/clip_b32_raw.npz")
    p.add_argument("--split", default="outputs/split.json")
    p.add_argument("--modality", choices=["text", "image", "both"], default="both")
    p.add_argument("--fusion", choices=["concat", "late", "film", "gated", "cgate"], default="gated")
    p.add_argument("--flip", action="store_true", help="average original + flipped image features")
    p.add_argument("--extra-text", default=None,
                   help="optional npz with extra text features (e.g. RoBERTa) concatenated to CLIP text")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--loss", choices=["ce", "wce", "focal", "wce_ls"], default="ce")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--mod-dropout", type=float, default=0.0)
    p.add_argument("--aux-weight", type=float, default=0.3)
    p.add_argument("--select", choices=["acc", "macro_f1"], default="acc",
                   help="validation metric used for checkpoint selection")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--out", default=None)
    p.add_argument("--save-dir", default=None, help="save best checkpoint of every seed here")
    p.add_argument("--save-prefix", default=None)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    train_df, _ = pd.read_csv(os.path.join(args.root, "train.txt")), None
    tr_df, va_df = make_split(train_df, out_path=args.split)
    idx_map, text, image = load_feature_arrays(args.features, flip=args.flip,
                                               extra_text=args.extra_text)
    print(f"text dim {text.shape[1]}, image dim {image.shape[1]}")

    class_weights = None
    if args.loss in {"wce", "wce_ls"}:
        y_tr = [LABEL2ID[t] for t in tr_df["tag"]]
        class_weights = build_class_weights(y_tr)

    t0 = time.time()
    runs = []
    for seed in args.seeds:
        best = train_one_seed(args, seed, idx_map, text, image, tr_df, va_df, device, class_weights)
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            prefix = args.save_prefix or f"{args.modality}_{args.fusion}"
            torch.save({"state": best["state_dict"], "config": vars(args), "seed": seed,
                        "best_epoch": best["epoch"], "metrics": best["metrics"],
                        "text_dim": int(text.shape[1]), "image_dim": int(image.shape[1])},
                       os.path.join(args.save_dir, f"{prefix}_seed{seed}.pt"))
        best_clean = {k: v for k, v in best.items() if k not in {"state_dict", "logits"}}
        best_clean["seed"] = seed
        runs.append(best_clean)
        print(f"seed {seed}: best epoch {best['epoch']} | acc {best['metrics']['acc']:.4f} "
              f"| macro_f1 {best['metrics']['macro_f1']:.4f}")

    accs = [r["metrics"]["acc"] for r in runs]
    mf1 = [r["metrics"]["macro_f1"] for r in runs]
    wf1 = [r["metrics"]["weighted_f1"] for r in runs]
    summary = {
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(mf1)), "macro_f1_std": float(np.std(mf1)),
        "weighted_f1_mean": float(np.mean(wf1)), "weighted_f1_std": float(np.std(wf1)),
    }
    result = {"config": vars(args), "seeds": args.seeds, "runs": runs, "summary": summary,
              "elapsed_sec": time.time() - t0}
    print(f"SUMMARY {args.modality}/{args.fusion}: acc {summary['acc_mean']:.4f}±{summary['acc_std']:.4f}, "
          f"macro_f1 {summary['macro_f1_mean']:.4f}±{summary['macro_f1_std']:.4f}")

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
