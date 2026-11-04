"""
Kaggle kernel running GPU commands of this project (all GPU work goes to Kaggle): rebuilds under the unpacked code the
relative cache paths the scripts expect, from the mounted datasets, then runs COMMANDS in order and writes their outputs
to /kaggle/working/out. scripts/kaggle_job.py writes this file into the kernel folder with COMMANDS and MINUTES filled in.
"""
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

MINUTES = 690
COMMANDS = []

def _link(target: Path, source: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.symlink_to(source)

def prepare(input_root: str, work: str) -> Path:
    """The code directory under work, with data/cache/* and checkpoints/* in place, from the datasets under input_root."""
    root, code = Path(input_root), Path(work) / "code"
    with zipfile.ZipFile(next(root.rglob("code.bundle"))) as bundle:
        bundle.extractall(code)
    cache = code / "data" / "cache"
    fields_src = next(root.rglob("fields_rg*.npz")).parent
    for shard in root.rglob("rg*.npz"):
        _link(cache / "axl" / "train" / shard.name, shard)
    _link(cache / "axl" / "train_appendages.npz", fields_src / "train_appendages.npz")    # the cache dataset's annex is older
    for shard in fields_src.glob("fields_rg*.npz"):
        _link(cache / "axl_fields_shell" / "train" / shard.name[len("fields_"):], shard)
    for shard in root.rglob("fields_test_rg*.npz"):
        _link(cache / "axl_fields_shell" / "test" / shard.name[len("fields_test_"):], shard)
    for shard in root.rglob("test_rg*.npz"):
        if not shard.name.startswith(("fields_", "targets_")):
            _link(cache / "axl" / "test" / shard.name[len("test_"):], shard)
    for shard in root.rglob("fields_couples_rg*.npz"):
        _link(cache / "axl_fields_couples" / "test" / shard.name[len("fields_couples_"):], shard)
    _link(cache / "axl" / "test_appendages.npz", next(root.rglob("test_appendages.npz")))
    for pattern in ("kaggle058_*.npz", "fields_trial4_*.npz"):
        for reference in root.rglob(pattern):
            _link(cache / "haze" / reference.name, reference)
    for split in ("train", "test"):
        for shard in root.rglob(f"targets_{split}_rg*.npz"):
            _link(cache / "axl_code_targets" / split / shard.name[len(f"targets_{split}_"):], shard)
    if (code / "resume").exists():
        shutil.copytree(code / "resume", code / "checkpoints", dirs_exist_ok=True)
    return code

def run_commands(commands: list, cwd, minutes: float) -> list:
    """Exit code of each command in order, None for those past the budget: one failure does not cost the others."""
    began, codes = time.time(), []
    for command in commands:
        if (time.time() - began) / 60 >= minutes:
            print(f"Budget reached, skipped: {command}", flush=True)
            codes.append(None)
            continue
        print(" ".join(command), flush=True)
        codes.append(subprocess.run([sys.executable, *command], cwd=cwd).returncode)
    return codes

def main():
    code = prepare("/kaggle/input", "/kaggle/working")
    Path("/kaggle/working/out").mkdir(exist_ok=True)
    codes = run_commands(COMMANDS, code, MINUTES)
    print(f"Exit codes: {codes}", flush=True)
    if any(c != 0 for c in codes):
        sys.exit(1)

if __name__ == "__main__":
    main()
