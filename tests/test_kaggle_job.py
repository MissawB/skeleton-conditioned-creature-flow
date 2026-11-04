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


def _run_inputs(tmp_path, checkpoint=True):
    inputs = tmp_path / "input"
    for folder, names in {"axl-cache-train": ["rg0000.npz", "train_appendages.npz"],
                          "axl-fields-train": ["fields_rg0000.npz", "train_appendages.npz"],
                          "axl-fields-eval": ["test_rg0000.npz", "test_appendages.npz", "fields_test_rg0000.npz",
                                              "kaggle058_val_8192.npz", "fields_trial4_val.npz"]}.items():
        (inputs / folder).mkdir(parents=True)
        for name in names:
            np.savez(inputs / folder / name, origin=np.array(folder))
    (inputs / "creature-body-code").mkdir()
    with zipfile.ZipFile(inputs / "creature-body-code" / "code.bundle", "w") as z:
        z.writestr("scripts/eval_fields.py", "print('hi')")
        if checkpoint:
            z.writestr("resume/fields_trial14/model_epoch_080.pt", "weights")
    return inputs


def test_run_kernel_links_the_relative_paths_of_the_scripts(tmp_path):
    from scripts import kaggle_run_kernel as run
    code = run.prepare(str(_run_inputs(tmp_path)), str(tmp_path / "work"))
    cache = code / "data" / "cache"
    origin = lambda p: str(np.load(p)["origin"])
    assert (code / "scripts" / "eval_fields.py").exists()
    assert origin(cache / "axl" / "train" / "rg0000.npz") == "axl-cache-train"
    assert origin(cache / "axl" / "train_appendages.npz") == "axl-fields-train"     # the cache dataset's annex is older
    assert origin(cache / "axl" / "test" / "rg0000.npz") == "axl-fields-eval"
    assert origin(cache / "axl" / "test_appendages.npz") == "axl-fields-eval"
    assert origin(cache / "axl_fields_shell" / "train" / "rg0000.npz") == "axl-fields-train"
    assert origin(cache / "axl_fields_shell" / "test" / "rg0000.npz") == "axl-fields-eval"
    assert origin(cache / "haze" / "kaggle058_val_8192.npz") == "axl-fields-eval"
    assert (code / "checkpoints" / "fields_trial14" / "model_epoch_080.pt").read_text() == "weights"
    assert not (cache / "axl_fields_couples").exists()


def test_run_kernel_links_the_chimera_parents(tmp_path):
    from scripts import kaggle_run_kernel as run
    inputs = _run_inputs(tmp_path)
    np.savez(inputs / "axl-fields-eval" / "fields_couples_rg0007.npz", origin=np.array("c"))
    code = run.prepare(str(inputs), str(tmp_path / "work"))
    assert (code / "data" / "cache" / "axl_fields_couples" / "test" / "rg0007.npz").exists()
    assert not (code / "data" / "cache" / "axl" / "test" / "rg0007.npz").exists()


def test_run_kernel_links_code_targets_when_mounted(tmp_path):
    from scripts import kaggle_run_kernel as run
    inputs = _run_inputs(tmp_path)
    assert not (run.prepare(str(inputs), str(tmp_path / "w1")) / "data" / "cache" / "axl_code_targets").exists()
    (inputs / "axl-code-targets").mkdir()
    for name in ("targets_train_rg0003.npz", "targets_test_rg0001.npz"):
        np.savez(inputs / "axl-code-targets" / name, origin=np.array("t"))
    targets = run.prepare(str(inputs), str(tmp_path / "w2")) / "data" / "cache" / "axl_code_targets"
    assert (targets / "train" / "rg0003.npz").exists() and (targets / "test" / "rg0001.npz").exists()


def test_run_kernel_runs_every_command_and_reports_failures(tmp_path):
    from scripts import kaggle_run_kernel as run
    ok = "import pathlib; pathlib.Path('done.txt').write_text('x')"
    assert run.run_commands([["-c", "raise SystemExit(3)"], ["-c", ok]], tmp_path, minutes=5) == [3, 0]
    assert (tmp_path / "done.txt").exists()


def test_run_kernel_starts_nothing_past_its_budget(tmp_path):
    from scripts import kaggle_run_kernel as run
    assert run.run_commands([["-c", "pass"]], tmp_path, minutes=0) == [None]


def test_run_metadata_mounts_the_eval_dataset(tmp_path):
    from scripts.kaggle_job import run_metadata, write_run_kernel
    m = run_metadata()
    assert m["id"] == "missawb/creature-gpu-run" and m["is_private"] and m["enable_gpu"] and not m["enable_internet"]
    assert "missawb/axl-fields-eval" in m["dataset_sources"] and "missawb/axl-code-targets" not in m["dataset_sources"]
    assert "missawb/axl-code-targets" in run_metadata(targets=True)["dataset_sources"]
    write_run_kernel(str(tmp_path), ["scripts/eval_fields.py --set val --out '/kaggle/working/out/a b.npz'"], 120)
    source = (tmp_path / "kernel.py").read_text(encoding="utf-8")
    assert "MINUTES = 120" in source and "['scripts/eval_fields.py', '--set', 'val', '--out', '/kaggle/working/out/a b.npz']" in source


def test_eval_dataset_prefixes_test_shards(tmp_path):
    from scripts.kaggle_job import eval_dataset
    cache, fields, haze = tmp_path / "cache", tmp_path / "fields", tmp_path / "haze"
    (cache / "test").mkdir(parents=True); (fields / "test").mkdir(parents=True); haze.mkdir()
    np.savez(cache / "test" / "rg0000.npz", a=np.zeros(1))
    np.savez(cache / "test_appendages.npz", a=np.zeros(1))
    np.savez(fields / "test" / "rg0000.npz", a=np.zeros(1))
    for name in ("kaggle058_val_8192.npz", "fields_trial4_val.npz", "fields_trial13_val.npz"):
        np.savez(haze / name, a=np.zeros(1))
    couples = tmp_path / "couples"
    (couples / "test").mkdir(parents=True)
    np.savez(couples / "test" / "rg0005.npz", a=np.zeros(1))
    eval_dataset(str(cache), str(fields), str(haze), str(tmp_path / "out"), str(couples))
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "dataset-metadata.json", "fields_couples_rg0005.npz", "fields_test_rg0000.npz", "fields_trial4_val.npz", "kaggle058_val_8192.npz",
        "test_appendages.npz", "test_rg0000.npz"]
