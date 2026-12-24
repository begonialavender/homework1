"""Optional auxiliary text expert: Twitter-RoBERTa sentiment model features.

cardiffnlp/twitter-roberta-base-sentiment-latest is a RoBERTa-base model
pre-trained on ~124M tweets and fine-tuned for 3-class sentiment.  We cache
its probabilities and pooled hidden states so they can be fused with CLIP
image features in the frozen-feature experiments.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import clean_text, read_metadata, read_text  # noqa: E402


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--model", default="cardiffnlp/twitter-roberta-base-sentiment-latest")
    p.add_argument("--out", default="outputs/features/roberta_twitter.npz")
    p.add_argument("--clean", action="store_true")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval().to(device)
    train_df, test_df = read_metadata(args.root)
    guids = [int(g) for g in list(train_df["guid"]) + list(test_df["guid"])]

    probs, feats, cls_feats, logits_list = [], [], [], []
    for i in tqdm(range(0, len(guids), args.batch_size)):
        texts = [read_text(args.root, g) for g in guids[i:i + args.batch_size]]
        if args.clean:
            texts = [clean_text(t) for t in texts]
        enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        logits = out.logits.float()
        logits_list.append(logits.cpu().numpy())
        h = out.hidden_states[-1].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        feats.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy())
        cls_feats.append(h[:, 0].cpu().numpy())
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())

    # model label order for this checkpoint is negative / neutral / positive
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, guids=np.array(guids, dtype=np.int64),
                        probs=np.concatenate(probs), logits=np.concatenate(logits_list),
                        meanpool=np.concatenate(feats), cls=np.concatenate(cls_feats),
                        id2label=np.array([model.config.id2label[j] for j in range(3)]))
    print("saved", args.out, "labels:", model.config.id2label)


if __name__ == "__main__":
    main()
