"""Dataset loading, text cleaning and reproducible train/validation split."""
from __future__ import annotations

import html
import json
import os
import re
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_SPACE_RE = re.compile(r"\s+")


def read_metadata(root: str):
    train_df = pd.read_csv(os.path.join(root, "train.txt"))
    test_df = pd.read_csv(os.path.join(root, "test_without_label.txt"))
    return train_df, test_df


def read_text(root: str, guid) -> str:
    path = os.path.join(root, "data", f"{guid}.txt")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def image_path(root: str, guid) -> str:
    return os.path.join(root, "data", f"{guid}.jpg")


def clean_text(text: str) -> str:
    """Basic tweet normalisation used by the 'clean' preprocessing setting."""
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = _URL_RE.sub(" ", text)
    text = re.sub(r"^RT\s+", "", text.strip())
    text = _MENTION_RE.sub(" ", text)
    # keep hashtag words as plain words: "#happy day" -> "happy day"
    text = _HASHTAG_RE.sub(r"\1", text)
    # shrink character elongation: "soooo" -> "soo"
    text = _REPEAT_RE.sub(r"\1\1", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def make_split(train_df: pd.DataFrame, val_ratio: float = 0.2, seed: int = 42,
               out_path: str | None = None):
    """Stratified train/val split.  Cached to disk so every experiment shares it."""
    if out_path and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("val_ratio") == val_ratio and saved.get("seed") == seed:
            val_guids = set(saved["val_guids"])
            val_df = train_df[train_df["guid"].isin(val_guids)].reset_index(drop=True)
            tr_df = train_df[~train_df["guid"].isin(val_guids)].reset_index(drop=True)
            return tr_df, val_df
    tr_df, val_df = train_test_split(
        train_df, test_size=val_ratio, random_state=seed, stratify=train_df["tag"]
    )
    tr_df = tr_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "val_ratio": val_ratio,
                "seed": seed,
                "train_guids": [int(g) for g in tr_df["guid"]],
                "val_guids": [int(g) for g in val_df["guid"]],
            }, f, indent=1)
    return tr_df, val_df
