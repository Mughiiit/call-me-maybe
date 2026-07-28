"""JSON file input and output.

Both helpers report a problem in plain language and exit with status 1
rather than raising, so a missing or malformed file never reaches the
user as a traceback. Files are opened through context managers so the
handles are always released.
"""

import json
import sys
from pathlib import Path
from typing import Any


def load_json(file_path: str) -> list[dict[str, Any]]:
    """Load a JSON array of objects from a file.

    Args:
        file_path: Path to the JSON file to read.

    Returns:
        The parsed JSON array.

    Exits:
        With status 1 if the file is missing, unreadable, not valid
        JSON, or does not contain a JSON array.
    """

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
    """Write data to a JSON file, creating parent directories.

    Args:
        data: The list of result objects to serialise.
        file_path: Path to the JSON file to write.

    Exits:
        With status 1 if the directory cannot be created or the file
        cannot be written.
    """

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
