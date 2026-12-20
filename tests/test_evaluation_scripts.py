from pathlib import Path
from unittest.mock import MagicMock
import pytest

import scripts.dataset.prepare_v4_bg_dataset as prep_v4_module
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


def test_all_config_yamls_use_portable_relative_paths():
    from pathlib import PurePosixPath, PureWindowsPath
    import yaml

    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    yaml_files = sorted(configs_dir.glob("*.yaml"))
    assert len(yaml_files) >= 1

    forbidden = ("C:/", "C:\\", "OneDrive", "/Users/")
    for yaml_file in yaml_files:
        text = yaml_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Non-portable path token {token!r} found in {yaml_file.name}"
        parsed = yaml.safe_load(text)
        assert isinstance(parsed, dict)
        raw_path = parsed.get("path")
        assert isinstance(raw_path, str) and raw_path.strip()
        assert not PureWindowsPath(raw_path).is_absolute(), f"Windows absolute path in {yaml_file.name}: {raw_path}"
        assert not PurePosixPath(raw_path).is_absolute(), f"POSIX absolute path in {yaml_file.name}: {raw_path}"

    v4_cfg = yaml.safe_load((configs_dir / "origami_seg_v4_bg_balanced.yaml").read_text(encoding="utf-8"))
    assert v4_cfg["path"] == "data/origami_seg_v4_bg_balanced"


def test_prepare_v4_bg_dataset_to_portable_path(tmp_path):
    root = tmp_path / "repo"
    inside = root / "data" / "origami_seg_v4_bg_balanced"
    outside = tmp_path / "external_dataset"
    inside.mkdir(parents=True)
    outside.mkdir(parents=True)

    assert prep_v4_module.to_portable_path(inside, root=root) == "data/origami_seg_v4_bg_balanced"
    assert prep_v4_module.to_portable_path(outside, root=root) == outside.resolve().as_posix()


def test_audit_dataset_leakage_main_resolves_relative_paths_from_non_root_cwd(monkeypatch, tmp_path):
    ds_dir = tmp_path / "data" / "ds"
    bench_dir = tmp_path / "data" / "bench"
    ds_dir.mkdir(parents=True)
    bench_dir.mkdir(parents=True)
    other_cwd = tmp_path / "nested" / "dir"
    other_cwd.mkdir(parents=True)

    captured = {}

    def fake_audit(target, benchmark_bg_dir=None):
        captured["target"] = target
        captured["benchmark_bg_dir"] = benchmark_bg_dir
        return True

    mock_args = MagicMock(dir="data/ds", benchmark_bg_dir="data/bench")
    monkeypatch.setattr(audit_module, "ROOT", tmp_path)
    monkeypatch.setattr(audit_module, "parse_args", lambda: mock_args)
    monkeypatch.setattr(audit_module, "audit_dataset", fake_audit)
    monkeypatch.chdir(other_cwd)

    with pytest.raises(SystemExit) as exc_info:
        audit_module.main()

    assert exc_info.value.code == 0
    assert captured["target"] == ds_dir
    assert captured["benchmark_bg_dir"] == bench_dir


def test_eval_and_benchmark_resolved_ultralytics_yaml_from_non_root_cwd(monkeypatch, tmp_path):
    import yaml

    ds_dir = tmp_path / "data" / "ds"
    ds_dir.mkdir(parents=True)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True)
    data_yaml = cfg_dir / "rel.yaml"
    data_yaml.write_text("path: data/ds\ntrain: images/train\nval: images/val\ntest: images/test\n", encoding="utf-8")

    other_cwd = tmp_path / "scripts" / "evaluation"
    other_cwd.mkdir(parents=True)
    monkeypatch.setattr(eval_bench_module, "ROOT", tmp_path)
    monkeypatch.chdir(other_cwd)

    seen_yaml = {}

    class FakeMetric:
        map50 = 0.9
        map = 0.8
        mp = 0.95
        mr = 0.85

    class FakeResults:
        box = FakeMetric()
        seg = FakeMetric()
        names = {0: "Chk1"}

    class FakeModel:
        model_name = "fake"

        def val(self, data, split, imgsz, device, plots, workers, save_json):
            p = Path(data)
            seen_yaml["path_obj"] = p
            seen_yaml["parsed"] = yaml.safe_load(p.read_text(encoding="utf-8"))
            return FakeResults()

    metrics = eval_bench_module.evaluate_split(FakeModel(), "configs/rel.yaml", "val", 640, "cpu")
    assert metrics["seg_mAP50"] == 90.0
    assert seen_yaml["parsed"]["path"] == ds_dir.resolve().as_posix()
    assert seen_yaml["path_obj"] != data_yaml
    assert not seen_yaml["path_obj"].exists()


def test_resolved_ultralytics_yaml_edge_cases_and_cleanup(tmp_path):
    from scripts.path_utils import load_dataset_root_from_yaml, resolved_ultralytics_yaml

    sub_ds = tmp_path / "external" / "curated"
    sub_ds.mkdir(parents=True)
    dot_yaml = sub_ds / "data.yaml"
    dot_yaml.write_text("path: .\ntrain: images/train\nval: images/val\n", encoding="utf-8")

    created = {}
    with pytest.raises(RuntimeError, match="boom"):
        with resolved_ultralytics_yaml(dot_yaml, root=tmp_path / "other_root") as eff:
            created["path"] = eff
            assert eff != dot_yaml
            assert "path: " in eff.read_text(encoding="utf-8")
            assert sub_ds.resolve().as_posix() in eff.read_text(encoding="utf-8")
            raise RuntimeError("boom")
    assert not created["path"].exists()

    abs_yaml = tmp_path / "abs.yaml"
    abs_yaml.write_text(f"path: {sub_ds.resolve().as_posix()}\n", encoding="utf-8")
    with resolved_ultralytics_yaml(abs_yaml, root=tmp_path) as eff_abs:
        assert eff_abs == abs_yaml

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("just a string\n", encoding="utf-8")
    with resolved_ultralytics_yaml(bad_yaml, root=tmp_path) as eff_bad:
        assert eff_bad == bad_yaml

    null_path_yaml = tmp_path / "null_path.yaml"
    null_path_yaml.write_text("path: null\n", encoding="utf-8")
    fallback = tmp_path / "fallback"
    assert load_dataset_root_from_yaml(null_path_yaml, default_root=fallback, root=tmp_path) == fallback
    assert load_dataset_root_from_yaml(tmp_path / "missing.yaml", default_root=fallback, root=tmp_path) == fallback


def test_eval_and_benchmark_main_resolves_relative_model_from_non_root_cwd(monkeypatch, tmp_path):
    model_file = tmp_path / "checkpoints" / "yolo_runs" / "run12" / "weights" / "best.pt"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_bytes(b"weights")
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    other_cwd = tmp_path / "nested"
    other_cwd.mkdir()

    monkeypatch.setattr(eval_bench_module, "ROOT", tmp_path)
    monkeypatch.chdir(other_cwd)

    mock_args = MagicMock(
        name="run12",
        model="checkpoints/yolo_runs/run12/weights/best.pt",
        data="configs/missing.yaml",
        imgsz=640,
        device="cpu",
        extra_bg_dir="",
    )
    mock_args.name = "run12"
    monkeypatch.setattr(eval_bench_module, "parse_args", lambda: mock_args)

    loaded_models = []
    monkeypatch.setattr(eval_bench_module, "YOLO", lambda p: loaded_models.append(Path(p)) or MagicMock())
    monkeypatch.setattr(eval_bench_module, "evaluate_split", lambda *a, **kw: {"seg_mAP50": 95.0, "seg_mAP50_95": 90.0, "seg_precision": 97.0, "seg_recall": 93.0})
    monkeypatch.setattr(
        eval_bench_module,
        "benchmark_background_suppression",
        lambda *a, **kw: {
            "total_bg_images": 0,
            "excluded_train_overlap": 0,
            "predict_conf_floor": 0.01,
            "detections_at_010": 0,
            "detections_at_025": 0,
            "detections_at_050": 0,
            "max_conf_observed": 0.0,
            "worst_false_positive": None,
            "clean_rate_at_025": None,
            "clean_rate_at_050": None,
        },
    )

    eval_bench_module.main()
    assert loaded_models == [model_file]


def test_eval_run10_empty_bg_returns_none_clean_rates(tmp_path):
    empty_yaml = tmp_path / "data.yaml"
    empty_yaml.write_text(f"path: {tmp_path.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n", encoding="utf-8")

    class UnusedModel:
        def predict(self, *args, **kwargs):
            raise AssertionError("predict should not be called on 0 BG images")

    fp = eval_run10_module.benchmark_background_suppression(
        UnusedModel(),
        imgsz=640,
        device="cpu",
        data_yaml_path=empty_yaml,
    )
    assert fp["total_bg_images"] == 0
    assert fp["clean_rate_at_025"] is None
    assert fp["clean_rate_at_050"] is None


def test_analyze_run_errors_matching_and_categorization(tmp_path):
    import scripts.evaluation.analyze_run_errors as err_mod

    assert err_mod.compute_box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert err_mod.compute_box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

    lbl = tmp_path / "sample.txt"
    lbl.write_text("2 0.1 0.2 0.5 0.2 0.5 0.8 0.1 0.8\n", encoding="utf-8")
    parsed = err_mod.parse_yolo_seg_label(lbl, 100, 200)
    assert parsed == [(2, [10.0, 40.0, 50.0, 160.0])]

    tp_match = err_mod.match_predictions_to_gt(parsed, [(2, 0.9, [10.0, 40.0, 50.0, 160.0])])
    assert len(tp_match["tps"]) == 1
    assert len(tp_match["fps"]) == 0
    assert len(tp_match["fns"]) == 0
    assert err_mod.categorize_failure(parsed, [(2, 0.9, [10.0, 40.0, 50.0, 160.0])], tp_match, False) is None

    wrong_match = err_mod.match_predictions_to_gt(parsed, [(3, 0.8, [10.0, 40.0, 50.0, 160.0])])
    assert wrong_match["confusion_pairs"] == [(2, 3)]
    assert err_mod.categorize_failure(parsed, [(3, 0.8, [10.0, 40.0, 50.0, 160.0])], wrong_match, False) == "FP_WRONG_CLASS"

    bg_match = err_mod.match_predictions_to_gt([], [(0, 0.4, [0.0, 0.0, 10.0, 10.0])])
    assert err_mod.categorize_failure([], [(0, 0.4, [0.0, 0.0, 10.0, 10.0])], bg_match, True) == "FP_BACKGROUND"

    missed_match = err_mod.match_predictions_to_gt(parsed, [])
    assert err_mod.categorize_failure(parsed, [], missed_match, False) == "FN_MISSED"


def test_benchmark_temporal_verification_helpers():
    import scripts.evaluation.benchmark_temporal_verification as temp_mod

    assert temp_mod.extract_clip_and_frame_key(
        "session_006_noon_floor__001__VID_20260912_164051_f000018_time000633.jpg"
    ) == ("VID_20260912_164051", 18)
    assert temp_mod.extract_clip_and_frame_key(
        "session_004_train_blkwin_daylight__001__VID_20260827_162558_20260902_210841_011.jpg"
    ) == ("VID_20260827_162558", 1)
    assert temp_mod.extract_clip_and_frame_key(
        "session_004_train_blkwin_daylight__004__VID_20260827_162558_20260902_210842_125.jpg"
    ) == ("VID_20260827_162558", 4)
    assert temp_mod.extract_clip_and_frame_key(
        "session_004_train_blkwin_daylight__034__HnVideoEditor_2026_08_26_151202422_20260902_210238_113.jpg"
    ) == ("HnVideoEditor_2026_08_26_151202422", 34)
    assert temp_mod.extract_clip_and_frame_key(
        "unseen_hn_VID_20261205_155127_f0042.jpg"
    ) == ("VID_20261205_155127", 42)

    preds = [
        {"recognized": True, "step_number": 2, "confidence": 80.0, "top_gap": 20.0},
        {"recognized": False, "step_number": None, "confidence": 0.0, "top_gap": 0.0},
        {"recognized": True, "step_number": 2, "confidence": 82.0, "top_gap": 22.0},
        {"recognized": True, "step_number": 2, "confidence": 85.0, "top_gap": 24.0},
        {"recognized": True, "step_number": 2, "confidence": 90.0, "top_gap": 30.0},
    ]
    out = temp_mod.replay_clip_temporal(preds, target_step=2, match_streak_required=3, min_confidence=55.0, min_top_gap=12.0)
    assert out == {"unlocked": True, "unlock_frame_idx": 4, "delay_frames": 5}
    out["frames"] = len(preds)

    short_pos = {"unlocked": False, "unlock_frame_idx": None, "delay_frames": None, "frames": 1}

    neg = temp_mod.replay_clip_temporal(preds, target_step=3, match_streak_required=3, min_confidence=55.0, min_top_gap=12.0)
    assert neg["unlocked"] is False
    neg["frames"] = len(preds)

    summary = temp_mod.summarize_temporal_metrics([out, short_pos], [neg], fps_estimate=5.0, min_frames_for_eligibility=3)
    assert summary["frr_pct"] == 50.0
    assert summary["eligible_frr_pct"] == 0.0
    assert summary["far_pct"] == 0.0
    assert summary["eligible_far_pct"] == 0.0
    assert summary["mean_delay_frames"] == 5.0
    assert summary["mean_delay_sec_at_fps"] == 1.0


def test_benchmark_system_performance_helpers():
    import scripts.evaluation.benchmark_system_performance as sys_mod

    empty = sys_mod.summarize_latencies([])
    assert empty["count"] == 0
    assert empty["p50_ms"] is None

    stats = sys_mod.summarize_latencies([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["count"] == 5
    assert stats["mean_ms"] == 30.0
    assert stats["p50_ms"] == 30.0
    assert stats["min_ms"] == 10.0
    assert stats["max_ms"] == 50.0
    assert sys_mod.get_process_rss_mb() > 0.0

