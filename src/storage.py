import json
import os
import tempfile


def write_json_safely(file_path, data):
    directory = os.path.dirname(file_path)
    os.makedirs(directory, exist_ok=True)
    file_descriptor, temp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
            json.dump(data, file)
        os.replace(temp_path, file_path)
    except (OSError, TypeError, ValueError):
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return False
    return True


def read_json_file(file_path):
    if not os.path.exists(file_path):
        return None
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None
