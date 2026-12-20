from contextlib import contextmanager
import tempfile
from pathlib import Path
from typing import Optional
import yaml

ROOT = Path(__file__).resolve().parents[1]


def to_portable_path(path: Path, root: Path = ROOT) -> str:
    """Return a POSIX path relative to root when possible, else an absolute POSIX path."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve_project_path(raw: str, root: Path = ROOT) -> Path:
    """Resolve raw path from CWD first, falling back to project root when present."""
    candidate = Path(raw)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    root_candidate = root / candidate
    if root_candidate.exists():
        return root_candidate
    return candidate


def _resolve_yaml_dataset_dir(raw_path: Path, data_yaml: Path, root: Path = ROOT) -> Path:
    if raw_path.is_absolute():
        return raw_path
    root_candidate = (root / raw_path).resolve()
    if root_candidate.exists():
        return root_candidate
    yaml_relative = (data_yaml.resolve().parent / raw_path).resolve()
    if yaml_relative.exists():
        return yaml_relative
    return root_candidate


def load_dataset_root_from_yaml(
    data_yaml_path: Optional[Path],
    default_root: Path,
    root: Path = ROOT,
) -> Path:
    """Safely load dataset root directory from a YOLO YAML config."""
    if data_yaml_path is None or not data_yaml_path.exists():
        return default_root
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        return default_root
    raw_value = cfg.get("path")
    if not isinstance(raw_value, str) or not raw_value.strip():
        return default_root
    return _resolve_yaml_dataset_dir(Path(raw_value.strip()), data_yaml_path, root=root)


@contextmanager
def resolved_ultralytics_yaml(data_yaml: Path, root: Path = ROOT):
    """Yield a YAML path whose dataset root is absolute so Ultralytics ignores CWD."""
    temp_path: Optional[Path] = None
    try:
        if data_yaml.exists():
            with open(data_yaml, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            if isinstance(cfg, dict) and isinstance(cfg.get("path"), str) and cfg["path"].strip():
                raw_path = Path(cfg["path"].strip())
                if not raw_path.is_absolute():
                    resolved_root = _resolve_yaml_dataset_dir(raw_path, data_yaml, root=root)
                    patched = dict(cfg)
                    patched["path"] = resolved_root.as_posix()
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        suffix=".yaml",
                        delete=False,
                        encoding="utf-8",
                    ) as tmp:
                        temp_path = Path(tmp.name)
                        yaml.safe_dump(patched, tmp, sort_keys=False, allow_unicode=True)
                    yield temp_path
                    return
        yield data_yaml
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
