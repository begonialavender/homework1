"""Run the controlled experiments on frozen CLIP features (fast, CPU-friendly)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = "outputs/features/clip_b32_raw.npz"
CLEAN = "outputs/features/clip_b32_clean.npz"
RES = "outputs/results"

BASE = ["--lr", "5e-4", "--wd", "0.05", "--dropout", "0.5", "--epochs", "50",
        "--label-smoothing", "0.1", "--aux-weight", "0.3", "--select", "acc",
        "--seeds", "42", "43", "44"]

EXPERIMENTS = {
    # --- unimodal baselines -------------------------------------------------
    "frozen_text_raw": (RAW, ["--modality", "text"]),
    "frozen_image_raw": (RAW, ["--modality", "image"]),
    "frozen_image_flip": (RAW, ["--modality", "image", "--flip"]),
    "frozen_text_clean": (CLEAN, ["--modality", "text"]),
    # --- fusion architectures on raw features ------------------------------
    "frozen_concat_raw": (RAW, ["--modality", "both", "--fusion", "concat"]),
    "frozen_late_raw": (RAW, ["--modality", "both", "--fusion", "late"]),
    "frozen_film_raw": (RAW, ["--modality", "both", "--fusion", "film"]),
    "frozen_gated_raw": (RAW, ["--modality", "both", "--fusion", "gated"]),
    # --- fusion architectures with flipped-image feature averaging ---------
    "frozen_concat_flip": (RAW, ["--modality", "both", "--fusion", "concat", "--flip"]),
    "frozen_late_flip": (RAW, ["--modality", "both", "--fusion", "late", "--flip"]),
    "frozen_film_flip": (RAW, ["--modality", "both", "--fusion", "film", "--flip"]),
    "frozen_gated_flip": (RAW, ["--modality", "both", "--fusion", "gated", "--flip"]),
    # --- text cleaning -----------------------------------------------------
    "frozen_late_clean_flip": (CLEAN, ["--modality", "both", "--fusion", "late", "--flip"]),
    "frozen_gated_clean_flip": (CLEAN, ["--modality", "both", "--fusion", "gated", "--flip"]),
    # --- loss / imbalance --------------------------------------------------
    "frozen_loss_ce_nols": (RAW, ["--modality", "both", "--fusion", "gated", "--flip",
                                  "--label-smoothing", "0.0"]),
    "frozen_loss_wce_ls": (RAW, ["--modality", "both", "--fusion", "gated", "--flip",
                                 "--loss", "wce_ls"]),
    "frozen_loss_focal": (RAW, ["--modality", "both", "--fusion", "gated", "--flip",
                                "--loss", "focal"]),
    # --- modality dropout / auxiliary loss ---------------------------------
    "frozen_gated_flip_md02": (RAW, ["--modality", "both", "--fusion", "gated", "--flip",
                                     "--mod-dropout", "0.2"]),
    "frozen_gated_flip_noaux": (RAW, ["--modality", "both", "--fusion", "gated", "--flip",
                                      "--aux-weight", "0.0"]),
}


def main():
    only = set(sys.argv[1:])
    os.makedirs(os.path.join(ROOT, RES), exist_ok=True)
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    for name, (feat, extra) in EXPERIMENTS.items():
        if only and name not in only:
            continue
        out = os.path.join(RES, name + ".json")
        cmd = [sys.executable, "-m", "src.train_head", "--features", feat, "--out", out] + BASE + extra
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        summary = [l for l in r.stdout.splitlines() if l.startswith("SUMMARY")]
        print(f"{name}: {summary[0] if summary else 'FAILED ' + r.stderr[-300:]}", flush=True)


if __name__ == "__main__":
    main()
