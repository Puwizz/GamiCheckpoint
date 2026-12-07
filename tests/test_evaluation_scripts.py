from pathlib import Path
from unittest.mock import MagicMock
import pytest

import scripts.evaluation.audit_dataset_leakage as audit_module
import scripts.evaluation.eval_and_benchmark as eval_bench_module
import scripts.evaluation.eval_and_benchmark_run10 as eval_run10_module


def test_audit_dataset_leakage_main_exit_success(monkeypatch):
    mock_args = MagicMock(dir="data/dummy_dir")
    monkeypatch.setattr(audit_module, "parse_args", lambda: mock_args)
    monkeypatch.setattr(audit_module, "audit_dataset", lambda target: True)

    with pytest.raises(SystemExit) as exc_info:
        audit_module.main()
    assert exc_info.value.code == 0


def test_audit_dataset_leakage_main_exit_failure(monkeypatch):
    mock_args = MagicMock(dir="data/dummy_dir")
    monkeypatch.setattr(audit_module, "parse_args", lambda: mock_args)
    monkeypatch.setattr(audit_module, "audit_dataset", lambda target: False)

    with pytest.raises(SystemExit) as exc_info:
        audit_module.main()
    assert exc_info.value.code == 1


def test_eval_and_benchmark_main_model_not_found_exit_failure(monkeypatch):
    mock_args = MagicMock(name="nonexistent_run", model=None, data="dummy.yaml", imgsz=640, device="cpu")
    monkeypatch.setattr(eval_bench_module, "parse_args", lambda: mock_args)
    monkeypatch.setattr(Path, "exists", lambda self: False)

    with pytest.raises(SystemExit) as exc_info:
        eval_bench_module.main()
    assert exc_info.value.code == 1


def test_eval_and_benchmark_run10_main_model_not_found_exit_failure(monkeypatch):
    mock_args = MagicMock(model=None, data="dummy.yaml", imgsz=640, device="cpu")
    monkeypatch.setattr(eval_run10_module, "parse_args", lambda: mock_args)
    monkeypatch.setattr(Path, "exists", lambda self: False)

    with pytest.raises(SystemExit) as exc_info:
        eval_run10_module.main()
    assert exc_info.value.code == 1


def _init_split_dirs(dataset_dir: Path) -> None:
    for split in ("train", "val", "test"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def _write_sample(dataset_dir: Path, split: str, stem: str, img_bytes: bytes, label_text: str) -> Path:
    img_path = dataset_dir / "images" / split / f"{stem}.jpg"
    lbl_path = dataset_dir / "labels" / split / f"{stem}.txt"
    img_path.write_bytes(img_bytes)
    lbl_path.write_text(label_text, encoding="utf-8")
    return img_path


def test_audit_dataset_catches_bg_session_leakage(tmp_path):
    _init_split_dirs(tmp_path)
    _write_sample(tmp_path, "train", "session_001_frame_01", b"train-orig", "0 0.1 0.1 0.2 0.2 0.3 0.3\n")
    # Leaked background belonging to val's session_004 placed inside train
    _write_sample(tmp_path, "train", "bg_session_004_leaked", b"train-bg-leaked", "")
    _write_sample(tmp_path, "val", "session_004_frame_01", b"val-orig", "0 0.1 0.1 0.2 0.2 0.3 0.3\n")
    _write_sample(tmp_path, "test", "session_006_frame_01", b"test-orig", "0 0.1 0.1 0.2 0.2 0.3 0.3\n")

    assert audit_module.audit_dataset(tmp_path) is False


def test_audit_dataset_catches_canonical_base_id_preaug_leakage(tmp_path):
    _init_split_dirs(tmp_path)
    # Augmented version in train (different bytes/MD5) of the same canonical frame as val
    _write_sample(
        tmp_path,
        "train",
        "session_001_frame_99_jpg.rf.abcdef123456",
        b"augmented-bytes",
        "0 0.1 0.1 0.2 0.2 0.3 0.3\n",
    )
    _write_sample(tmp_path, "val", "session_004_frame_01", b"val-orig", "0 0.1 0.1 0.2 0.2 0.3 0.3\n")
    _write_sample(
        tmp_path,
        "val",
        "session_001_frame_99_jpg",
        b"original-bytes",
        "0 0.1 0.1 0.2 0.2 0.3 0.3\n",
    )
    _write_sample(tmp_path, "test", "session_006_frame_01", b"test-orig", "0 0.1 0.1 0.2 0.2 0.3 0.3\n")

    assert audit_module.audit_dataset(tmp_path) is False


def test_audit_dataset_benchmark_bg_dir_overlap_and_disjoint(tmp_path):
    ds_dir = tmp_path / "dataset"
    _init_split_dirs(ds_dir)
    _write_sample(ds_dir, "train", "bg_hardneg_01", b"shared-train-bg-bytes", "")
    _write_sample(ds_dir, "val", "session_004_frame_01", b"val-orig", "0 0.1 0.1 0.2 0.2 0.3 0.3\n")
    _write_sample(ds_dir, "test", "session_006_frame_01", b"test-orig", "0 0.1 0.1 0.2 0.2 0.3 0.3\n")

    leaky_bench = tmp_path / "leaky_bench"
    leaky_bench.mkdir()
    (leaky_bench / "dup_bg.jpg").write_bytes(b"shared-train-bg-bytes")
    assert audit_module.audit_dataset(ds_dir, benchmark_bg_dir=leaky_bench) is False

    clean_bench = tmp_path / "clean_bench"
    clean_bench.mkdir()
    (clean_bench / "unseen_bg.jpg").write_bytes(b"truly-unseen-bg-bytes")
    assert audit_module.audit_dataset(ds_dir, benchmark_bg_dir=clean_bench) is True


def test_benchmark_background_suppression_excludes_train_overlap(tmp_path):
    ds_dir = tmp_path / "dataset"
    _init_split_dirs(ds_dir)
    _write_sample(ds_dir, "train", "bg_hardneg_train", b"overlap-bytes", "")
    _write_sample(ds_dir, "val", "session_004_frame_01", b"val-bytes", "0 0.1 0.1 0.2 0.2 0.3 0.3\n")
    unseen_test_bg = _write_sample(ds_dir, "test", "bg_session_006_unseen", b"unseen-test-bg-bytes", "")

    extra_bg_dir = tmp_path / "extra_bg"
    extra_bg_dir.mkdir()
    (extra_bg_dir / "leaked_from_train.jpg").write_bytes(b"overlap-bytes")
    unseen_extra_bg = extra_bg_dir / "truly_unseen_extra.jpg"
    unseen_extra_bg.write_bytes(b"unseen-extra-bg-bytes")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(f"path: {ds_dir.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n", encoding="utf-8")

    predicted_sources = []

    class FakeBoxes:
        def __len__(self):
            return 0

    class FakeResult:
        boxes = FakeBoxes()
        names = {0: "Chk1"}

    class FakeModel:
        def predict(self, source, conf, imgsz, device, verbose):
            predicted_sources.append(Path(source).name)
            return [FakeResult()]

    fp = eval_bench_module.benchmark_background_suppression(
        FakeModel(),
        data_yaml,
        imgsz=640,
        device="cpu",
        extra_bg_dir=extra_bg_dir,
    )

    assert fp["excluded_train_overlap"] == 1
    assert fp["total_bg_images"] == 2
    assert set(predicted_sources) == {unseen_test_bg.name, unseen_extra_bg.name}


def test_eval_and_benchmark_main_relative_model_path_no_same_file_error(monkeypatch, tmp_path):
    canonical = tmp_path / "checkpoints" / "yolo_runs" / "run12" / "weights" / "best.pt"
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_bytes(b"weights")
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(eval_bench_module, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)

    mock_args = MagicMock(
        name="run12",
        model="checkpoints/yolo_runs/run12/weights/best.pt",
        data="dummy.yaml",
        imgsz=640,
        device="cpu",
        extra_bg_dir="",
    )
    mock_args.name = "run12"
    monkeypatch.setattr(eval_bench_module, "parse_args", lambda: mock_args)

    copy_calls = []
    monkeypatch.setattr(
        eval_bench_module.shutil,
        "copy2",
        lambda src, dst: copy_calls.append((src, dst)),
    )
    monkeypatch.setattr(eval_bench_module, "YOLO", lambda path: MagicMock())
    monkeypatch.setattr(eval_bench_module, "evaluate_split", lambda *a, **kw: {"seg_mAP50": 95.0, "seg_mAP50_95": 90.0, "seg_precision": 97.0, "seg_recall": 93.0})
    monkeypatch.setattr(
        eval_bench_module,
        "benchmark_background_suppression",
        lambda *a, **kw: {
            "total_bg_images": 1,
            "excluded_train_overlap": 0,
            "predict_conf_floor": 0.01,
            "detections_at_010": 0,
            "detections_at_025": 0,
            "detections_at_050": 0,
            "max_conf_observed": 0.0,
            "worst_false_positive": None,
            "clean_rate_at_025": 100.0,
            "clean_rate_at_050": 100.0,
        },
    )

    eval_bench_module.main()

    assert copy_calls == []
    assert (tmp_path / "docs" / "RUN12_BENCHMARK_REPORT.md").exists()
    assert (tmp_path / "docs" / "run12_metrics.json").exists()


def test_benchmark_background_suppression_empty_bg_returns_none_clean_rates(tmp_path):
    ds_dir = tmp_path / "dataset"
    _init_split_dirs(ds_dir)
    _write_sample(ds_dir, "val", "session_004_frame_01", b"val-bytes", "0 0.1 0.1 0.2 0.2 0.3 0.3\n")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(f"path: {ds_dir.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n", encoding="utf-8")

    class UnusedModel:
        def predict(self, *args, **kwargs):
            raise AssertionError("predict should not be called when there are 0 BG images")

    fp = eval_bench_module.benchmark_background_suppression(
        UnusedModel(),
        data_yaml,
        imgsz=640,
        device="cpu",
    )

    assert fp["total_bg_images"] == 0
    assert fp["clean_rate_at_025"] is None
    assert fp["clean_rate_at_050"] is None


def test_benchmark_background_suppression_relative_yaml_path_resolved_from_root(monkeypatch, tmp_path):
    ds_dir = tmp_path / "ds"
    _init_split_dirs(ds_dir)
    bg_img = _write_sample(ds_dir, "test", "bg_session_006_rel", b"rel-bg-bytes", "")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: ds\ntrain: images/train\nval: images/val\ntest: images/test\n", encoding="utf-8")

    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.setattr(eval_bench_module, "ROOT", tmp_path)
    monkeypatch.chdir(other_cwd)

    class FakeBoxes:
        def __len__(self):
            return 0

    class FakeResult:
        boxes = FakeBoxes()
        names = {0: "Chk1"}

    predicted = []

    class FakeModel:
        def predict(self, source, conf, imgsz, device, verbose):
            predicted.append(Path(source).name)
            return [FakeResult()]

    fp = eval_bench_module.benchmark_background_suppression(
        FakeModel(),
        data_yaml,
        imgsz=640,
        device="cpu",
    )

    assert fp["total_bg_images"] == 1
    assert predicted == [bg_img.name]


def test_benchmark_background_suppression_captures_sub_010_max_conf(tmp_path):
    import numpy as np

    ds_dir = tmp_path / "dataset"
    _init_split_dirs(ds_dir)
    _write_sample(ds_dir, "test", "bg_session_006_sub", b"sub-010-bytes", "")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(f"path: {ds_dir.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n", encoding="utf-8")

    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

        def __getitem__(self, idx):
            return FakeTensor(self._arr[idx])

        def item(self):
            return self._arr.item()

    class FakeBoxes:
        conf = FakeTensor([0.04])
        cls = FakeTensor([0])

        def __len__(self):
            return 1

    class FakeResult:
        boxes = FakeBoxes()
        names = {0: "Chk1"}

    recorded_confs = []

    class FakeModel:
        def predict(self, source, conf, imgsz, device, verbose):
            recorded_confs.append(conf)
            return [FakeResult()]

    fp = eval_bench_module.benchmark_background_suppression(
        FakeModel(),
        data_yaml,
        imgsz=640,
        device="cpu",
    )

    assert recorded_confs == [0.01]
    assert fp["predict_conf_floor"] == 0.01
    assert fp["max_conf_observed"] == 0.04
    assert fp["detections_at_010"] == 0
    assert fp["detections_at_025"] == 0
    assert fp["detections_at_050"] == 0
    assert fp["clean_rate_at_025"] == 100.0
    assert fp["clean_rate_at_050"] == 100.0

