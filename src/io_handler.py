import json
import sys
from pathlib import Path
from typing import Any


def load_json(file_path: str) -> list[dict[str, Any]]:
    """Load and parse a JSON file."""

    path = Path(file_path)

    if not path.exists():
        print(f"Error: File not found: {file_path}")
        sys.exit(1)

    try:
        with open(path, "r") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {file_path}: {e}")
        sys.exit(1)
    except OSError as e:
        print(f"Error: Could not read {file_path}: {e}")
        sys.exit(1)

    if not isinstance(data, list):
        print(f"Error: Expected a JSON array in {file_path}, "
              f"got {type(data).__name__}")
        sys.exit(1)

    return data


def save_json(data: list[dict[str, Any]], file_path: str) -> None:
    """Save data to a JSON file."""

    path = Path(file_path)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"Error: Could not create directory {path.parent}: {e}")
        sys.exit(1)

    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except OSError as e:
        print(f"Error: Could not write to {file_path}: {e}")
        sys.exit(1)
