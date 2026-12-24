"""Collect experiment results and build report figures / bad-case tables."""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import ID2LABEL, image_path, make_split, read_text  # noqa: E402
from src.losses import compute_metrics  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "outputs/results")
FIG = os.path.join(ROOT, "outputs/figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(RES, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def summary_table():
    rows = []
    for path in sorted(glob.glob(os.path.join(RES, "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name in {"smoke"} or name.startswith("tune_"):
            continue
        d = json.load(open(path, encoding="utf-8"))
        if "summary" not in d:
            continue
        s = d["summary"]
        rows.append({"experiment": name, "acc_mean": s["acc_mean"], "acc_std": s["acc_std"],
                     "macro_f1_mean": s["macro_f1_mean"], "macro_f1_std": s["macro_f1_std"],
                     "weighted_f1_mean": s.get("weighted_f1_mean")})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "summary.csv"), index=False)
    print(df.round(4).to_string(index=False))


def fig_comparison():
    groups = [
        ("Text only\nCLIP", "frozen_text_raw"),
        ("Text only\nCLIP clean", "frozen_text_clean"),
        ("Text only\nRoBERTa-Tw", "frozen_roberta_text"),
        ("Text only\nCLIP+RoBERTa", "frozen_cliprob_text"),
        ("Image only\nCLIP", "frozen_image_raw"),
        ("Image only\nCLIP+flip", "frozen_image_flip"),
        ("Concat\n(hybrid)", "frozen_hybrid_concat_flip"),
        ("Late\n(hybrid)", "frozen_hybrid_late_flip"),
        ("FiLM\n(hybrid)", "frozen_hybrid_film_flip"),
        ("Gated\n(hybrid)", "frozen_hybrid_gated_flip"),
        ("Gated noaux\n(final)", "final_hybrid"),
    ]
    accs, acc_s, mf1s, mf1_s = [], [], [], []
    for _, name in groups:
        d = load(name)["summary"]
        accs.append(d["acc_mean"] * 100); acc_s.append(d["acc_std"] * 100)
        mf1s.append(d["macro_f1_mean"] * 100); mf1_s.append(d["macro_f1_std"] * 100)
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8.2, 3.15), dpi=200)
    c_acc, c_f1 = "#1F4E79", "#C55A11"
    ax.bar(x - 0.19, accs, width=0.36, yerr=acc_s, capsize=2.5, color=c_acc, label="Accuracy")
    ax.bar(x + 0.19, mf1s, width=0.36, yerr=mf1_s, capsize=2.5, color=c_f1, label="Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.8, rotation=18, ha="right")
    ax.set_ylim(50, 88)
    ax.set_ylabel("Validation score (%)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.axvline(5.5, color="grey", linestyle="--", linewidth=0.7)
    ax.axvline(9.5, color="grey", linestyle="--", linewidth=0.7)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_comparison.{ext}"), bbox_inches="tight")
    plt.close(fig)


def fig_diagnostics():
    val = np.load(os.path.join(RES, "val_probs_final.npz"))
    y = val["y"]; pred = val["probs"].argmax(1)
    m = compute_metrics(y, pred)
    cm = np.array(m["confusion_matrix"])
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0), dpi=200,
                             gridspec_kw={"width_ratios": [1.0, 1.25, 1.0]})
    # (a) confusion matrix
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "black")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(["neg", "neu", "pos"], fontsize=7.5)
    ax.set_yticklabels(["neg", "neu", "pos"], fontsize=7.5)
    ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("True", fontsize=8)
    ax.set_title("(a) Confusion matrix (val, ensemble)", fontsize=8.2)

    # (b) fine-tune curves
    ax = axes[1]
    for name, label, color in [("ft_late_aug", "CAF-CLIP (late+aug, 8 ep)", "#7F7F7F")]:
        pass
    base = load("ft_base")["runs"][0]["log"]
    late = load("ft_late_aug")["runs"][0]["log"]
    ax.plot([l["epoch"] for l in base], [l["val_acc"] * 100 for l in base], "o-", ms=3,
            color="#1F4E79", label="CAF-CLIP gated acc")
    ax.plot([l["epoch"] for l in base], [l["val_macro_f1"] * 100 for l in base], "o--", ms=3,
            color="#1F4E79", alpha=0.55, label="CAF-CLIP gated macro-F1")
    ax.plot([l["epoch"] for l in late], [l["val_acc"] * 100 for l in late], "s-", ms=3,
            color="#C55A11", label="CAF-CLIP late+aug acc")
    ax.axhline(79.42, color="#548235", linestyle=":", linewidth=1.1, label="Final frozen hybrid acc")
    ax.set_xlabel("Epoch", fontsize=8); ax.set_ylabel("Validation score (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_ylim(57, 83)
    ax.set_title("(b) End-to-end LoRA fine-tuning curves", fontsize=8.2)
    ax.legend(fontsize=5.8, loc="lower right", frameon=False)
    ax.grid(alpha=0.25, linewidth=0.5)

    # (c) gate distribution
    ax = axes[2]
    gate = val["gate"]
    ax.hist(gate, bins=25, color="#8FAADC", edgecolor="white", linewidth=0.4)
    ax.axvline(gate.mean(), color="#C00000", linestyle="--", linewidth=1.1,
               label=f"mean={gate.mean():.3f}, std={gate.std():.3f}")
    ax.set_xlabel("Mean text-gate value $\\bar{g}$ per sample", fontsize=8)
    ax.set_ylabel("Samples", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("(c) Gate statistics (val)", fontsize=8.2)
    ax.legend(fontsize=6.8, frameon=False)
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_diagnostics.{ext}"), bbox_inches="tight")
    plt.close(fig)
    return m


def bad_cases():
    val = np.load(os.path.join(RES, "val_probs_final.npz"))
    y = val["y"]; probs = val["probs"]; pred = probs.argmax(1); conf = probs.max(1)
    train_df = pd.read_csv(os.path.join(ROOT, "train.txt"))
    _, va = make_split(train_df, out_path=os.path.join(ROOT, "outputs/split.json"))
    va = va.reset_index(drop=True)
    df = va.copy()
    df["true"] = [ID2LABEL[i] for i in y]
    df["pred"] = [ID2LABEL[i] for i in pred]
    df["confidence"] = conf
    df["text"] = [read_text(ROOT, int(g)).strip() for g in va["guid"]]
    err = df[df["true"] != df["pred"]].sort_values("confidence", ascending=False)
    err.to_csv(os.path.join(RES, "bad_cases.csv"), index=False)

    sel = err.head(12)
    W, H, cols, rows = 225, 190, 4, 3
    sheet = Image.new("RGB", (cols * W, rows * (H + 34)), "white")
    dr = ImageDraw.Draw(sheet)
    for i, (_, r) in enumerate(sel.iterrows()):
        im = Image.open(image_path(ROOT, int(r["guid"]))).convert("RGB")
        im.thumbnail((W - 10, H - 8))
        cx, cy = (i % cols) * W, (i // cols) * (H + 34)
        sheet.paste(im, (cx + (W - im.width) // 2, cy + (H - im.height) // 2))
        dr.text((cx + 6, cy + H + 2), f"#{int(r['guid'])}  T:{r['true']}  P:{r['pred']}  ({r['confidence']:.2f})",
                fill="black")
    sheet.save(os.path.join(FIG, "fig_badcases.jpg"), quality=92)
    if os.path.exists(os.path.join(FIG, "tmp_badcases.png")):
        os.remove(os.path.join(FIG, "tmp_badcases.png"))
    print("bad cases:", len(err), "saved", os.path.join(FIG, "fig_badcases.jpg"))


if __name__ == "__main__":
    summary_table()
    fig_comparison()
    m = fig_diagnostics()
    print("final ensemble val metrics:", {k: round(v, 4) for k, v in m.items() if isinstance(v, float)})
    print("per-class:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in m["per_class"].items()})
    bad_cases()
