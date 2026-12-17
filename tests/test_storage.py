import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.storage import read_json_file, write_json_safely


class StorageTests(unittest.TestCase):
    def test_nonfinite_write_preserves_standard_json_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            self.assertTrue(write_json_safely(path, {"cost": 1.5}))
            self.assertFalse(write_json_safely(path, {"cost": float("nan")}))
            self.assertEqual(read_json_file(path), {"cost": 1.5})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_relative_path_without_parent_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            # Use a basename only, as supported by the cache/stats constructors.
            previous = Path.cwd()
            try:
                os.chdir(directory)
                self.assertTrue(write_json_safely("state.json", {"requests": 1}))
                self.assertEqual(read_json_file("state.json"), {"requests": 1})
            finally:
                os.chdir(previous)

    def test_unusable_parent_returns_false(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "ordinary-file"
            parent.write_text("keep", encoding="utf-8")
            self.assertFalse(write_json_safely(parent / "state.json", {}))
            self.assertEqual(parent.read_text(encoding="utf-8"), "keep")

    def test_failed_replace_preserves_existing_state_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            self.assertTrue(write_json_safely(path, {"requests": 1}))
            with mock.patch("src.storage.os.replace", side_effect=OSError("cannot replace")):
                self.assertFalse(write_json_safely(path, {"requests": 2}))
            self.assertEqual(read_json_file(path), {"requests": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])
