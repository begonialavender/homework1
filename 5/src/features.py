"""Extract and cache frozen CLIP text/image features for every sample.

Cached features make every fusion architecture comparison train on exactly the
same inputs (a controlled comparison) and run in seconds on a laptop GPU.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # avoid Windows kernel hub crash in transformers 5.x
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, CLIPModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import clean_text, image_path, read_metadata, read_text  # noqa: E402


@torch.inference_mode()
def extract(args):
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.model).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    image_processor = processor.image_processor
    if device == "cuda":
        model = model.half().to(device)

    train_df, test_df = read_metadata(args.root)
    guids = [int(g) for g in list(train_df["guid"]) + list(test_df["guid"])]

    text_feats, img_feats, flip_feats = [], [], []
    bs_img, bs_txt = args.batch_size, 64
    n = len(guids)

    for start in tqdm(range(0, n, bs_img), desc="image"):
        batch_guids = guids[start:start + bs_img]
        imgs = [Image.open(image_path(args.root, g)).convert("RGB") for g in batch_guids]
        pv = image_processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        if device == "cuda":
            pv = pv.half()
        out = model.get_image_features(pixel_values=pv)
        feat = out.pooler_output if hasattr(out, "pooler_output") else out
        img_feats.append(feat.float().cpu().numpy())

        if args.flip:
            pv_f = torch.flip(pv, dims=[-1])
            out_f = model.get_image_features(pixel_values=pv_f)
            flip_feats.append(out_f.pooler_output.float().cpu().numpy())

        # free memory between batches
        del pv, out

    for start in tqdm(range(0, n, bs_txt), desc="text"):
        batch_guids = guids[start:start + bs_txt]
        texts = [read_text(args.root, g) for g in batch_guids]
        if args.clean:
            texts = [clean_text(t) for t in texts]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        out = model.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        feat = out.pooler_output if hasattr(out, "pooler_output") else out
        text_feats.append(feat.float().cpu().numpy())
        del enc, out

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload = {
        "guids": np.array(guids, dtype=np.int64),
        "text": np.concatenate(text_feats),
        "image": np.concatenate(img_feats),
        "image_flip": np.concatenate(flip_feats) if flip_feats else np.zeros((0,)),
        "model": np.array(args.model),
        "clean": np.array(bool(args.clean)),
    }
    np.savez_compressed(args.out, **payload)
    print(f"saved {args.out}: text {payload['text'].shape}, image {payload['image'].shape}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--model", default="openai/clip-vit-base-patch32")
    p.add_argument("--out", default="outputs/features/clip_b32.npz")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--flip", action="store_true", help="also cache horizontally flipped image features")
    p.add_argument("--clean", action="store_true", help="apply tweet cleaning before tokenisation")
    args = p.parse_args()
    t0 = time.time()
    extract(args)
    print(f"elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
