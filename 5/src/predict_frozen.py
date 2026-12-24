"""Predict val/test with saved frozen-feature fusion checkpoints (ensemble over seeds)."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import ID2LABEL, make_split, read_metadata  # noqa: E402
from src.losses import compute_metrics  # noqa: E402
from src.models import FeatureFusion  # noqa: E402
from src.train_head import load_feature_arrays  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--split", default="outputs/split.json")
    p.add_argument("--mode", choices=["test", "val"], default="test")
    p.add_argument("--out-pred", default="outputs/test_predictions.txt")
    p.add_argument("--out-npz", default="outputs/results/test_probs_frozen.npz")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    train_df, test_df = read_metadata(args.root)
    df = make_split(train_df, out_path=args.split)[1] if args.mode == "val" else test_df[["guid"]]

    probs_all, pt_all, pv_all, gate_all = [], [], [], []
    for ck in args.ckpts:
        c = torch.load(ck, map_location="cpu", weights_only=False)
        cfg = c["config"]
        idx_map, text, image = load_feature_arrays(cfg["features"], flip=cfg["flip"],
                                                   extra_text=cfg.get("extra_text"))
        model = FeatureFusion(fusion=cfg["fusion"], hidden=cfg["hidden"],
                              embed_dim=cfg["embed_dim"], dropout=cfg["dropout"],
                              text_dim=c["text_dim"], image_dim=c["image_dim"]).to(device)
        model.load_state_dict(c["state"])
        model.eval()
        ids = np.array([idx_map[int(g)] for g in df["guid"]])
        with torch.no_grad():
            out = model(torch.tensor(text[ids], device=device), torch.tensor(image[ids], device=device))
        probs_all.append(torch.softmax(out["logits"].float(), dim=-1).cpu().numpy())
        pt_all.append(torch.softmax(out["logits_t"].float(), dim=-1).cpu().numpy())
        pv_all.append(torch.softmax(out["logits_v"].float(), dim=-1).cpu().numpy())
        if out.get("gate_vec") is not None:
            gate_all.append(out["gate_vec"].float().mean(dim=-1).cpu().numpy())
        print(f"loaded {ck}: seed {c['seed']} epoch {c['best_epoch']}")
    probs = np.mean(probs_all, axis=0)
    pred = probs.argmax(axis=-1)
    guids = [int(g) for g in df["guid"]]

    payload = {"guids": np.array(guids), "probs": probs,
               "probs_t": np.mean(pt_all, axis=0), "probs_v": np.mean(pv_all, axis=0)}
    if gate_all:
        payload["gate"] = np.mean(gate_all, axis=0)
    if args.mode == "val":
        y = np.array([{"negative": 0, "neutral": 1, "positive": 2}[t] for t in df["tag"]])
        payload["y"] = y
        m = compute_metrics(y, pred)
        print(f"VAL acc {m['acc']:.4f} | macro_f1 {m['macro_f1']:.4f} | weighted_f1 {m['weighted_f1']:.4f}")
        print("confusion", m["confusion_matrix"])
    else:
        os.makedirs(os.path.dirname(args.out_pred), exist_ok=True)
        with open(args.out_pred, "w", encoding="utf-8", newline="\n") as f:
            f.write("guid,tag\n")
            for g, pid in zip(guids, pred):
                f.write(f"{g},{ID2LABEL[int(pid)]}\n")
        import pandas as pd
        print("wrote", args.out_pred, pd.Series([ID2LABEL[int(p)] for p in pred]).value_counts().to_dict())
    if args.out_npz:
        os.makedirs(os.path.dirname(args.out_npz), exist_ok=True)
        np.savez(args.out_npz, **payload)


if __name__ == "__main__":
    main()
