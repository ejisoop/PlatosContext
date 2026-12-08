"""Download every model and dataset the experiments use into the project (./hf_cache, ./data).

usage: python download_assets.py [--skip-7b] [--skip-hybrids]
All models are public and ungated (no HF token needed). Total ~45 GB with the 7B models, ~16 GB without.
"""
import argparse, os, shutil

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "hf_cache")
SMALL = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "LiquidAI/LFM2-1.2B"]
HYBRID = ["ibm-granite/granite-4.0-h-1b-base", "tiiuae/Falcon-H1-1.5B-Base"]  # alignment study only
BIG = ["Qwen/Qwen2.5-7B", "allenai/OLMo-2-1124-7B"]  # 7B follow-up only

ap = argparse.ArgumentParser()
ap.add_argument("--skip-7b", action="store_true")
ap.add_argument("--skip-hybrids", action="store_true")
a = ap.parse_args()

models = SMALL + ([] if a.skip_hybrids else HYBRID) + ([] if a.skip_7b else BIG)
for r in models:
    snapshot_download(r, cache_dir=CACHE, max_workers=4,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "tokenizer*", "vocab*", "merges*"])
    print("ok", r, flush=True)

os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
dst = os.path.join(ROOT, "data", "wikitext103_validation.parquet")
if not os.path.exists(dst):
    p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
                        repo_type="dataset", cache_dir=CACHE)
    shutil.copy(p, dst)
print("ok data/wikitext103_validation.parquet")
