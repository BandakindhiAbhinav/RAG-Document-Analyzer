import os
import json
from typing import Dict, List

STATUS_FILE = "document_status.json"


def _repo_root() -> str:
    return os.path.abspath(os.path.dirname(__file__))


def status_path() -> str:
    return os.path.join(_repo_root(), STATUS_FILE)


def scan_data_folder(data_dir: str = "data") -> List[str]:
    """Return list of PDF filenames in data_dir (basename only)."""
    p = os.path.join(_repo_root(), data_dir)
    if not os.path.exists(p):
        return []
    files = [f for f in os.listdir(p) if f.lower().endswith(".pdf")]
    files.sort()
    return files


def load_status() -> Dict[str, bool]:
    path = status_path()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_status(status: Dict[str, bool]) -> None:
    path = status_path()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)


def ensure_defaults(data_dir: str = "data") -> Dict[str, bool]:
    """Scan data folder and ensure every file has an entry in the status map.

    New files default to True (ACTIVE).
    """
    files = scan_data_folder(data_dir)
    status = load_status()
    changed = False
    for fn in files:
        if fn not in status:
            status[fn] = True
            changed = True
    # Remove entries for files that no longer exist
    removed = [k for k in list(status.keys()) if k not in files]
    for k in removed:
        del status[k]
        changed = True
    if changed:
        save_status(status)
    return status


def set_status(filename: str, enabled: bool) -> None:
    status = load_status()
    status[filename] = bool(enabled)
    save_status(status)


def get_active_files(data_dir: str = "data") -> List[str]:
    status = ensure_defaults(data_dir)
    return [fn for fn, v in status.items() if v]


def get_all_status(data_dir: str = "data") -> Dict[str, bool]:
    return ensure_defaults(data_dir)
