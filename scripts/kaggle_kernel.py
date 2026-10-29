"""
Kaggle kernel for the body training: rebuilds the cache layout from the private dataset (shards and appendage annex at
its root), unpacks the code bundle, puts the resume checkpoint in place, then runs scripts/train_axl.py with --resume.
scripts/kaggle_job.py writes this file into the kernel folder with MINUTES, CONFIG and TRAIN_ARGS filled in.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

MINUTES = 690
CONFIG = "configs/appendage_config.yaml"
TRAIN_ARGS = []

def prepare(input_root: str, work: str):
    """(code dir, cache dir, checkpoint dir) under work, from the datasets mounted under input_root."""
    root, work = Path(input_root), Path(work)
    annex = next(root.rglob("train_appendages.npz"))
    cache = work / "cache"
    (cache / "train").mkdir(parents=True, exist_ok=True)
    for shard in sorted(annex.parent.glob("rg*.npz")):
        target = cache / "train" / shard.name
        if not target.exists():
            target.symlink_to(shard)
    if not (cache / annex.name).exists():
        (cache / annex.name).symlink_to(annex)
    code = work / "code"
    with zipfile.ZipFile(next(root.rglob("code.bundle"))) as bundle:
        bundle.extractall(code)
    checkpoints = work / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for resume in sorted((code / "resume").glob("model_epoch_*.pt")) if (code / "resume").exists() else []:
        shutil.copy(resume, checkpoints / resume.name)
    return code, cache, checkpoints

def main():
    import torch
    code, cache, checkpoints = prepare("/kaggle/input", "/kaggle/working")
    precision = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    print(f"GPU {torch.cuda.get_device_name(0)} | torch {torch.__version__} | {precision}", flush=True)
    command = [sys.executable, "scripts/train_axl.py", "--config", CONFIG, "--resume", "--cache-dir", str(cache),
               "--checkpoint-dir", str(checkpoints), "--max-minutes", str(MINUTES), "--mixed-precision", precision, *TRAIN_ARGS]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=code, check=True)

if __name__ == "__main__":
    main()
