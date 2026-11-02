import json
import zipfile
import numpy as np
from scripts import kaggle_kernel as kernel_script
from scripts.kaggle_job import cache_dataset, kernel_metadata, make_bundle


def test_bundle_contains_only_code_and_given_files(tmp_path):
    extra = tmp_path / "model_epoch_003.pt"
    extra.write_bytes(b"checkpoint")
    files = make_bundle(str(tmp_path / "code"), {"resume/model_epoch_003.pt": str(extra)})
    assert "scripts/train_axl.py" in files and "configs/appendage_config.yaml" in files
    assert "resume/model_epoch_003.pt" in files and "scripts/kaggle_kernel.py" in files
    assert not any(f.startswith(("data/cache", "checkpoints", "build", ".superpowers")) or "kaggle.json" in f for f in files)
    meta = json.loads((tmp_path / "code" / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "missawb/creature-body-code"
    # one archive file whose name Kaggle does not unpack: the kernel opens it itself
    assert zipfile.is_zipfile(tmp_path / "code" / "code.bundle")


def test_kernel_metadata_is_private_gpu_offline():
    m = kernel_metadata(690, "configs/appendage_config.yaml", ["--epochs", "10"])
    assert m["is_private"] and m["enable_gpu"] and not m["enable_internet"]
    assert m["dataset_sources"] == ["missawb/axl-cache-train", "missawb/creature-body-code"]
    assert m["id"] == "missawb/creature-body-train" and m["code_file"] == "kernel.py" and m["kernel_type"] == "script"


def test_cache_dataset_links_train_shards_only(tmp_path):
    cache = tmp_path / "cache"
    for split in ("train", "test"):
        (cache / split).mkdir(parents=True)
        np.savez(cache / split / "rg0000.npz", a=np.zeros(3))
        (cache / split / "rg0000.rejects.json").write_text("{}")
        np.savez(cache / f"{split}_appendages.npz", a=np.zeros(3))
    size = cache_dataset(str(cache), str(tmp_path / "out"))
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["dataset-metadata.json", "rg0000.npz", "train_appendages.npz"]
    assert size == sum((tmp_path / "out" / n).stat().st_size for n in ("rg0000.npz", "train_appendages.npz"))


def test_kernel_prepares_cache_and_code(tmp_path):
    inputs = tmp_path / "input"
    (inputs / "axl-cache-train").mkdir(parents=True)
    np.savez(inputs / "axl-cache-train" / "rg0000.npz", a=np.zeros(3))
    np.savez(inputs / "axl-cache-train" / "train_appendages.npz", a=np.zeros(3))
    (inputs / "creature-body-code").mkdir()
    with zipfile.ZipFile(inputs / "creature-body-code" / "code.bundle", "w") as z:
        z.writestr("scripts/train_axl.py", "print('hi')")
        z.writestr("resume/model_epoch_002.pt", "ckpt")
    code, cache, checkpoints = kernel_script.prepare(str(inputs), str(tmp_path / "work"))
    assert (code / "scripts" / "train_axl.py").exists()
    assert (cache / "train" / "rg0000.npz").exists() and (cache / "train_appendages.npz").exists()
    assert [p.name for p in checkpoints.iterdir()] == ["model_epoch_002.pt"]


def test_fields_dataset_renames_field_shards_and_takes_the_current_annex(tmp_path):
    from scripts.kaggle_job import fields_dataset
    fields, cache = tmp_path / "fields", tmp_path / "cache"
    for split in ("train", "test"):
        (fields / split).mkdir(parents=True)
        np.savez(fields / split / "rg0000.npz", a=np.zeros(3))
        (fields / split / "rg0000.rejects.json").write_text("{}")
    cache.mkdir()
    np.savez(cache / "train_appendages.npz", a=np.zeros(3))
    fields_dataset(str(fields), str(cache), str(tmp_path / "out"))
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["dataset-metadata.json", "fields_rg0000.npz", "train_appendages.npz"]
    assert json.loads((tmp_path / "out" / "dataset-metadata.json").read_text(encoding="utf-8"))["id"] == "missawb/axl-fields-train"


def test_fields_kernel_metadata_and_template(tmp_path):
    from scripts.kaggle_job import write_kernel
    m = kernel_metadata(600, "configs/fields_trial7.yaml", [], fields=True)
    assert m["id"] == "missawb/creature-fields-train" and m["is_private"] and not m["enable_internet"]
    assert m["dataset_sources"] == ["missawb/axl-cache-train", "missawb/axl-fields-train", "missawb/creature-body-code"]
    write_kernel(str(tmp_path), 600, "configs/other.yaml", ["--x"], fields=True)
    source = (tmp_path / "kernel.py").read_text(encoding="utf-8")
    assert "train_fields.py" in source and "MINUTES = 600" in source and "CONFIG = 'configs/other.yaml'" in source
    assert "TRAIN_ARGS = ['--x']" in source


def test_fields_kernel_prepares_both_caches(tmp_path):
    from scripts import kaggle_fields_kernel as fk
    inputs = tmp_path / "input"
    (inputs / "axl-cache-train").mkdir(parents=True)
    np.savez(inputs / "axl-cache-train" / "rg0000.npz", a=np.zeros(3))
    np.savez(inputs / "axl-cache-train" / "train_appendages.npz", old=np.zeros(3))
    (inputs / "axl-fields-train").mkdir()
    np.savez(inputs / "axl-fields-train" / "fields_rg0000.npz", f=np.zeros(3))
    np.savez(inputs / "axl-fields-train" / "train_appendages.npz", new=np.zeros(3))
    (inputs / "creature-body-code").mkdir()
    with zipfile.ZipFile(inputs / "creature-body-code" / "code.bundle", "w") as z:
        z.writestr("scripts/train_fields.py", "print('hi')")
    code, cache, fields, checkpoints = fk.prepare(str(inputs), str(tmp_path / "work"))
    assert (code / "scripts" / "train_fields.py").exists()
    assert "a" in np.load(cache / "train" / "rg0000.npz").files and "new" in np.load(cache / "train_appendages.npz").files
    assert "f" in np.load(fields / "train" / "rg0000.npz").files and not list(checkpoints.iterdir())
