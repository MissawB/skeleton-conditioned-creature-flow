"""
Prepares the Kaggle body training without sending anything: the private dataset of training shards (hard links, no
copy), the code bundle (tracked files plus an optional resume checkpoint) and the kernel folder. Uploads are done by
hand with the kaggle CLI, after the user agreed to the sizes printed here.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER = "missawb"
CACHE_DATASET, CODE_DATASET, KERNEL = f"{USER}/axl-cache-train", f"{USER}/creature-body-code", f"{USER}/creature-body-train"
CODE_PATHS = ("models", "data", "pipeline", "scripts", "configs", "requirements.txt")

def _metadata(folder: Path, dataset_id: str) -> None:
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": dataset_id.split("/")[1], "id": dataset_id, "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")

def cache_dataset(cache_dir: str, out_dir: str) -> int:
    """Training shards and the train appendage annex, flat at the dataset root; returns their size in bytes."""
    cache, out = Path(cache_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((cache / "train").glob("rg*.npz")) + [cache / "train_appendages.npz"]
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    for f in files:
        target = out / f.name
        if not target.exists():
            try:
                os.link(f, target)          # same volume: no extra disk space
            except OSError:
                shutil.copy2(f, target)
    _metadata(out, CACHE_DATASET)
    return sum(f.stat().st_size for f in files)

def make_bundle(out_dir: str, extra_files: dict) -> list:
    """code.bundle (a zip Kaggle leaves packed) with the tracked code and extra_files {name in bundle: local path}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tracked = subprocess.run(["git", "ls-files", *CODE_PATHS], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    with zipfile.ZipFile(out / "code.bundle", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in tracked:
            bundle.write(ROOT / name, name)
        for name, path in extra_files.items():
            bundle.write(path, name)
        names = bundle.namelist()
    _metadata(out, CODE_DATASET)
    return names

def kernel_metadata(minutes: int, config: str, train_args: list) -> dict:
    return {"id": KERNEL, "title": KERNEL.split("/")[1], "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "machine_shape": "", "dataset_sources": [CACHE_DATASET, CODE_DATASET], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}

def write_kernel(out_dir: str, minutes: int, config: str, train_args: list) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = (ROOT / "scripts" / "kaggle_kernel.py").read_text(encoding="utf-8")
    source = source.replace("MINUTES = 690", f"MINUTES = {minutes}").replace(
        'CONFIG = "configs/appendage_config.yaml"', f"CONFIG = {config!r}").replace("TRAIN_ARGS = []", f"TRAIN_ARGS = {train_args!r}")
    (out / "kernel.py").write_text(source, encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(minutes, config, train_args), indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--cache-dir", default="data/cache/axl")
    e.add_argument("--out", default="build/kaggle/axl-cache-train")
    b = sub.add_parser("bundle")
    b.add_argument("--resume", default=None, help="checkpoint the next session starts from")
    b.add_argument("--out", default="build/kaggle/code")
    k = sub.add_parser("kernel")
    k.add_argument("--minutes", type=int, default=690)
    k.add_argument("--config", default="configs/appendage_config.yaml")
    k.add_argument("--out", default="build/kaggle/kernel")
    k.add_argument("train_args", nargs=argparse.REMAINDER, help="extra arguments for train_axl.py, after --")
    args = parser.parse_args()
    if args.command == "export":
        size = cache_dataset(args.cache_dir, args.out)
        print(f"{args.out}: {size / 1e9:.2f} GB ({CACHE_DATASET}, private)")
    elif args.command == "bundle":
        extra = {f"resume/{Path(args.resume).name}": args.resume} if args.resume else {}
        names = make_bundle(args.out, extra)
        print(f"{args.out}/code.bundle: {len(names)} files, {(Path(args.out) / 'code.bundle').stat().st_size / 1e6:.1f} MB ({CODE_DATASET}, private)")
    else:
        extra = [a for a in args.train_args if a != "--"]
        write_kernel(args.out, args.minutes, args.config, extra)
        print(f"{args.out}: kernel.py + kernel-metadata.json ({KERNEL}, private, GPU, {args.minutes} min, {' '.join(extra)})")

if __name__ == "__main__":
    main()
