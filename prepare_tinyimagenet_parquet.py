# -*- coding: utf-8 -*-
"""Convert the HuggingFace TinyImageNet parquet files to the official folder layout."""
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent
DOWNLOADS = ROOT / "data" / "downloads"
OUT = ROOT / "data" / "raw" / "tiny-imagenet-200"


def convert_train():
    path = DOWNLOADS / "tiny_train.parquet"
    pf = pq.ParquetFile(path)
    total = 0
    for batch in pf.iter_batches(batch_size=1000, columns=["image", "label"]):
        rows = batch.to_pylist()
        for row in rows:
            label = int(row["label"])
            folder = OUT / "train" / f"class{label:03d}" / "images"
            folder.mkdir(parents=True, exist_ok=True)
            image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            image.save(folder / f"train_{total:06d}.JPEG", quality=95)
            total += 1
    print("train images", total)


def convert_valid():
    path = DOWNLOADS / "tiny_valid.parquet"
    pf = pq.ParquetFile(path)
    images = OUT / "val" / "images"
    images.mkdir(parents=True, exist_ok=True)
    lines = []
    total = 0
    for batch in pf.iter_batches(batch_size=1000, columns=["image", "label"]):
        for row in batch.to_pylist():
            label = int(row["label"])
            name = f"val_{total:06d}.JPEG"
            image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            image.save(images / name, quality=95)
            lines.append(f"{name}\tclass{label:03d}\t0\t0\t64\t64")
            total += 1
    (OUT / "val" / "val_annotations.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("val images", total)


if __name__ == "__main__":
    convert_train()
    convert_valid()
    print("saved", OUT)
