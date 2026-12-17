import json
import os
import tempfile


def write_json_safely(file_path, data):
    directory = os.path.dirname(file_path) or "."
    temp_path = None
    try:
        os.makedirs(directory, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False
        ) as file:
            temp_path = file.name
            json.dump(data, file, allow_nan=False)
        os.replace(temp_path, file_path)
        return True
    except (OSError, TypeError, ValueError):
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                # Cleanup can fail for the same reason that the write failed.
                pass
        return False


def read_json_file(file_path):
    if not os.path.exists(file_path):
        return None
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None
