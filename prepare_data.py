"""Download FeatureBench dataset from HuggingFace and save as parquet."""
import os
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
DATA_DIR.mkdir(exist_ok=True)

print("Downloading LiberCoders/FeatureBench from HuggingFace...")
ds = load_dataset("LiberCoders/FeatureBench")

for split_name, split_ds in ds.items():
    out_path = DATA_DIR / f"{split_name}.parquet"
    split_ds.to_parquet(str(out_path))
    print(f"  {split_name}: {len(split_ds)} tasks -> {out_path}")

print("Done.")
