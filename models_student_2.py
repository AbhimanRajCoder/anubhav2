import json
from pathlib import Path


def read_sessions(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_sessions(path: Path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def reset_sessions(path: Path):
    write_sessions(path, [])