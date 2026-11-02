"""
Kaggle kernel for the per-joint field training: rebuilds the main cache (training shards of the cache dataset, appendage
annex of the fields dataset) and the field cache (fields_rg*.npz back to train/rg*.npz), unpacks the code bundle, puts
the resume checkpoint in place, then runs scripts/train_fields.py with --resume.
scripts/kaggle_job.py writes this file into the kernel folder with MINUTES, CONFIG and TRAIN_ARGS filled in.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

MINUTES = 690
CONFIG = "configs/fields_trial7.yaml"
TRAIN_ARGS = []

def _link(target: Path, source: Path) -> None:
    if not target.exists():
        target.symlink_to(source)

def prepare(input_root: str, work: str):
    """(code dir, cache dir, fields dir, checkpoint dir) under work, from the datasets mounted under input_root."""
    root, work = Path(input_root), Path(work)
    fields_src = next(root.rglob("fields_rg*.npz")).parent
    cache_src = next(p.parent for p in root.rglob("rg*.npz") if p.parent != fields_src)
    cache, fields = work / "cache", work / "fields"
    (cache / "train").mkdir(parents=True, exist_ok=True)
    (fields / "train").mkdir(parents=True, exist_ok=True)
    for shard in sorted(cache_src.glob("rg*.npz")):
        _link(cache / "train" / shard.name, shard)
    _link(cache / "train_appendages.npz", fields_src / "train_appendages.npz")    # the cache dataset's annex is older
    for shard in sorted(fields_src.glob("fields_rg*.npz")):
        _link(fields / "train" / shard.name[len("fields_"):], shard)
    code = work / "code"
    with zipfile.ZipFile(next(root.rglob("code.bundle"))) as bundle:
        bundle.extractall(code)
    checkpoints = work / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for resume in sorted((code / "resume").glob("model_epoch_*.pt")) if (code / "resume").exists() else []:
        shutil.copy(resume, checkpoints / resume.name)
    return code, cache, fields, checkpoints

def main():
    import torch
    code, cache, fields, checkpoints = prepare("/kaggle/input", "/kaggle/working")
    precision = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    print(f"GPU {torch.cuda.get_device_name(0)} | torch {torch.__version__} | {precision}", flush=True)
    command = [sys.executable, "scripts/train_fields.py", "--config", CONFIG, "--resume", "--cache-dir", str(cache),
               "--fields-dir", str(fields), "--checkpoint-dir", str(checkpoints), "--max-minutes", str(MINUTES),
               "--mixed-precision", precision, *TRAIN_ARGS]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=code, check=True)

if __name__ == "__main__":
    main()
