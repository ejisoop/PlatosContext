"""Download every model and dataset the experiments use into the project (./hf_cache, ./data).

usage: python download_assets.py [--skip-7b] [--skip-hybrids] [--checkpoints] [--checkpoints-only]
All models are public and ungated (no HF token needed). Total ~45 GB with the 7B models, ~16 GB without.
--checkpoints also downloads the fitted donor->recipient maps (239 MB) from the GitHub release into ./checkpoints.
"""
import argparse, hashlib, os, shutil, tarfile, urllib.request

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "hf_cache")
SMALL = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "LiquidAI/LFM2-1.2B"]
HYBRID = ["ibm-granite/granite-4.0-h-1b-base", "tiiuae/Falcon-H1-1.5B-Base"]  # alignment study only
BIG = ["Qwen/Qwen2.5-7B", "allenai/OLMo-2-1124-7B"]  # 7B follow-up only

ap = argparse.ArgumentParser()
ap.add_argument("--skip-7b", action="store_true")
ap.add_argument("--skip-hybrids", action="store_true")
ap.add_argument("--checkpoints", action="store_true", help="also download the map checkpoints")
ap.add_argument("--checkpoints-only", action="store_true", help="only download the map checkpoints")
a = ap.parse_args()

RELEASE = "https://github.com/ejisoop/PlatosContext/releases/download/v1.0/maps_d0.8_fold0.tar.gz"
SHA256 = "c84e6573b2a04ec20ee59375ad42ac89721f13151456661a00a5f422d6860b14"


def get_checkpoints():
    dst = os.path.join(ROOT, "checkpoints", "maps_d0.8_fold0")
    if os.path.isdir(dst) and len(os.listdir(dst)) == 20:
        print("ok checkpoints/maps_d0.8_fold0 (already present)")
        return
    tgz = os.path.join(ROOT, "checkpoints", "maps_d0.8_fold0.tar.gz")
    os.makedirs(os.path.dirname(tgz), exist_ok=True)
    urllib.request.urlretrieve(RELEASE, tgz)
    h = hashlib.sha256(open(tgz, "rb").read()).hexdigest()
    assert h == SHA256, f"checksum mismatch: {h}"
    with tarfile.open(tgz) as t:
        t.extractall(ROOT, filter="data")
    os.remove(tgz)
    print("ok checkpoints/maps_d0.8_fold0 (20 files)")


if a.checkpoints_only:
    get_checkpoints()
    raise SystemExit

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

if a.checkpoints:
    get_checkpoints()
