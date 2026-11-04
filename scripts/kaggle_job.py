"""
Prepares the Kaggle body or field training without sending anything: the private datasets of training shards (hard
links, no copy), the code bundle (tracked files plus an optional resume checkpoint) and the kernel folder. Uploads are done by
hand with the kaggle CLI, after the user agreed to the sizes printed here.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER = "missawb"
CACHE_DATASET, CODE_DATASET, KERNEL = f"{USER}/axl-cache-train", f"{USER}/creature-body-code", f"{USER}/creature-body-train"
FIELDS_DATASET, FIELDS_KERNEL = f"{USER}/axl-fields-train", f"{USER}/creature-fields-train"
EVAL_DATASET, TARGETS_DATASET, RUN_KERNEL = f"{USER}/axl-fields-eval", f"{USER}/axl-code-targets", f"{USER}/creature-gpu-run"
CODE_PATHS = ("models", "data", "pipeline", "scripts", "configs", "requirements.txt")

def _metadata(folder: Path, dataset_id: str) -> None:
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": dataset_id.split("/")[1], "id": dataset_id, "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")

def _link_all(files: dict, out: Path) -> int:
    """Hard links {name: source} into out; returns their size in bytes."""
    out.mkdir(parents=True, exist_ok=True)
    for name, f in files.items():
        target = out / name
        if not target.exists():
            try:
                os.link(f, target)          # same volume: no extra disk space
            except OSError:
                shutil.copy2(f, target)
    return sum(f.stat().st_size for f in files.values())

def _train_shards(folder: Path) -> list:
    return [f for f in sorted((folder / "train").glob("rg*.npz")) if not f.name.endswith(".tmp.npz")]

def cache_dataset(cache_dir: str, out_dir: str) -> int:
    """Training shards and the train appendage annex, flat at the dataset root; returns their size in bytes."""
    cache = Path(cache_dir)
    size = _link_all({f.name: f for f in _train_shards(cache) + [cache / "train_appendages.npz"]}, Path(out_dir))
    _metadata(Path(out_dir), CACHE_DATASET)
    return size

def fields_dataset(fields_dir: str, cache_dir: str, out_dir: str) -> int:
    """
    Training field shards renamed fields_rg*.npz (their names clash with the cache shards once mounted) and the current
    train appendage annex, flat at the dataset root; returns their size in bytes.
    """
    files = {f"fields_{f.name}": f for f in _train_shards(Path(fields_dir))}
    files["train_appendages.npz"] = Path(cache_dir) / "train_appendages.npz"
    size = _link_all(files, Path(out_dir))
    _metadata(Path(out_dir), FIELDS_DATASET)
    return size

def eval_dataset(cache_dir: str, fields_dir: str, haze_dir: str, out_dir: str, couples_dir: str = "data/cache/axl_fields_couples") -> int:
    """
    What scoring on Kaggle reads beyond the training datasets, flat at the dataset root: test shards of the main cache
    (test_rg*) and of the field cache (fields_test_rg*), the test annex, the reference and ceiling clouds of the 60 + 60
    creatures. Returns their size in bytes.
    """
    cache, haze = Path(cache_dir), Path(haze_dir)
    shards = lambda folder: [f for f in sorted((folder / "test").glob("rg*.npz")) if not f.name.endswith(".tmp.npz")]
    files = {f"test_{f.name}": f for f in shards(cache)}
    files.update({f"fields_test_{f.name}": f for f in shards(Path(fields_dir))})
    files.update({f"fields_couples_{f.name}": f for f in shards(Path(couples_dir))})   # the hand-picked chimera parents
    files["test_appendages.npz"] = cache / "test_appendages.npz"
    for pattern in ("kaggle058_*_8192.npz", "fields_trial4_*.npz"):
        files.update({f.name: f for f in sorted(haze.glob(pattern))})
    size = _link_all(files, Path(out_dir))
    _metadata(Path(out_dir), EVAL_DATASET)
    return size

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

def kernel_metadata(minutes: int, config: str, train_args: list, fields: bool = False) -> dict:
    kernel = FIELDS_KERNEL if fields else KERNEL
    sources = [CACHE_DATASET, FIELDS_DATASET, CODE_DATASET] if fields else [CACHE_DATASET, CODE_DATASET]
    return {"id": kernel, "title": kernel.split("/")[1], "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "machine_shape": "", "dataset_sources": sources, "competition_sources": [],
            "kernel_sources": [], "model_sources": []}

def write_kernel(out_dir: str, minutes: int, config: str, train_args: list, fields: bool = False) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    template = "kaggle_fields_kernel.py" if fields else "kaggle_kernel.py"
    source = (ROOT / "scripts" / template).read_text(encoding="utf-8")
    default_config = "configs/fields_trial7.yaml" if fields else "configs/appendage_config.yaml"
    source = source.replace("MINUTES = 690", f"MINUTES = {minutes}").replace(
        f'CONFIG = "{default_config}"', f"CONFIG = {config!r}").replace("TRAIN_ARGS = []", f"TRAIN_ARGS = {train_args!r}")
    (out / "kernel.py").write_text(source, encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(minutes, config, train_args, fields), indent=2), encoding="utf-8")

def run_metadata(targets: bool = False) -> dict:
    sources = [CACHE_DATASET, FIELDS_DATASET, EVAL_DATASET, CODE_DATASET] + ([TARGETS_DATASET] if targets else [])
    return {"id": RUN_KERNEL, "title": RUN_KERNEL.split("/")[1], "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "machine_shape": "", "dataset_sources": sources, "competition_sources": [], "kernel_sources": [], "model_sources": []}

def write_run_kernel(out_dir: str, commands: list, minutes: int, targets: bool = False) -> None:
    """Kernel folder running commands (strings as typed in a shell, the python interpreter left out) in order."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parsed = [shlex.split(c) for c in commands]
    source = (ROOT / "scripts" / "kaggle_run_kernel.py").read_text(encoding="utf-8")
    source = source.replace("MINUTES = 690", f"MINUTES = {minutes}").replace("COMMANDS = []", f"COMMANDS = {parsed!r}")
    (out / "kernel.py").write_text(source, encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(run_metadata(targets), indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--cache-dir", default="data/cache/axl")
    e.add_argument("--out", default="build/kaggle/axl-cache-train")
    f = sub.add_parser("fields-export")
    f.add_argument("--fields-dir", default="data/cache/axl_fields_shell")
    f.add_argument("--cache-dir", default="data/cache/axl")
    f.add_argument("--out", default="build/kaggle/axl-fields-train")
    v = sub.add_parser("eval-export")
    v.add_argument("--cache-dir", default="data/cache/axl")
    v.add_argument("--fields-dir", default="data/cache/axl_fields_shell")
    v.add_argument("--haze-dir", default="data/cache/haze")
    v.add_argument("--out", default="build/kaggle/axl-fields-eval")
    r = sub.add_parser("run")
    r.add_argument("--command", action="append", required=True, dest="commands", help="script and arguments, repeatable")
    r.add_argument("--minutes", type=int, default=690)
    r.add_argument("--targets", action="store_true", help="also mount the code targets")
    r.add_argument("--out", default="build/kaggle/run_kernel")
    b = sub.add_parser("bundle")
    b.add_argument("--resume", default=None, help="checkpoint the next session starts from")
    b.add_argument("--checkpoint", action="append", default=[], help="checkpoints/<name>/<file> to carry to code/checkpoints/<name>/<file>")
    b.add_argument("--out", default="build/kaggle/code")
    k = sub.add_parser("kernel")
    k.add_argument("--minutes", type=int, default=690)
    k.add_argument("--config", default="configs/appendage_config.yaml")
    k.add_argument("--out", default="build/kaggle/kernel")
    k.add_argument("--fields", action="store_true", help="the per-joint field training (scripts/train_fields.py)")
    k.add_argument("train_args", nargs=argparse.REMAINDER, help="extra arguments for the training script, after --")
    args = parser.parse_args()
    if args.command == "export":
        size = cache_dataset(args.cache_dir, args.out)
        print(f"{args.out}: {size / 1e9:.2f} GB ({CACHE_DATASET}, private)")
    elif args.command == "fields-export":
        size = fields_dataset(args.fields_dir, args.cache_dir, args.out)
        print(f"{args.out}: {size / 1e9:.2f} GB ({FIELDS_DATASET}, private)")
    elif args.command == "eval-export":
        size = eval_dataset(args.cache_dir, args.fields_dir, args.haze_dir, args.out)
        print(f"{args.out}: {size / 1e9:.2f} GB ({EVAL_DATASET}, private)")
    elif args.command == "run":
        write_run_kernel(args.out, args.commands, args.minutes, args.targets)
        print(f"{args.out}: kernel.py + kernel-metadata.json ({RUN_KERNEL}, private, GPU, {args.minutes} min, {len(args.commands)} commands)")
    elif args.command == "bundle":
        extra = {f"resume/{Path(args.resume).name}": args.resume} if args.resume else {}
        extra.update({f"resume/{Path(c).parent.name}/{Path(c).name}": c for c in args.checkpoint})
        names = make_bundle(args.out, extra)
        print(f"{args.out}/code.bundle: {len(names)} files, {(Path(args.out) / 'code.bundle').stat().st_size / 1e6:.1f} MB ({CODE_DATASET}, private)")
    else:
        extra = [a for a in args.train_args if a != "--"]
        write_kernel(args.out, args.minutes, args.config, extra, args.fields)
        kernel = FIELDS_KERNEL if args.fields else KERNEL
        print(f"{args.out}: kernel.py + kernel-metadata.json ({kernel}, private, GPU, {args.minutes} min, {args.config} {' '.join(extra)})")

if __name__ == "__main__":
    main()
