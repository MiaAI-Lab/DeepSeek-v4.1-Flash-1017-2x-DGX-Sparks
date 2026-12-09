"""Every engine patch has one README row, and every README row names a patch that exists.

The patch table in ``zig/patches/README.md`` is the only place that says what a patch switches on,
its default and what it does; the docs audit found rows that had drifted and patches added without a
row. The table and the folder must stay in step: a row naming a missing file sends a reader to a
patch that is not there, and a patch without a row is invisible to anyone reading the series.

Offline: reads the folder and the README only. ``PATCH_DIR`` and ``README`` point it at another copy.
"""
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH_DIR = Path(os.environ.get("PATCH_DIR") or ROOT / "zig" / "patches")
README = Path(os.environ.get("README") or PATCH_DIR / "README.md")

# A table row starts with a backticked patch file name; prose rows and the header do not.
ROW = re.compile(r"^\|\s*`([0-9]{4}-[^`]+\.patch)`\s*\|")


class PatchReadmeTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(README.is_file(), f"no README at {README}")
        self.text = README.read_text(encoding="utf-8")
        self.rows = {m.group(1) for m in (ROW.match(line) for line in self.text.splitlines()) if m}
        self.files = {p.name for p in PATCH_DIR.glob("[0-9][0-9][0-9][0-9]-*.patch")}

    def test_every_patch_has_a_row(self):
        missing = sorted(self.files - self.rows)
        self.assertEqual(missing, [], f"patches with no README row: {missing}")

    def test_every_row_names_a_patch(self):
        dangling = sorted(self.rows - self.files)
        self.assertEqual(dangling, [], f"README rows with no patch file: {dangling}")

    def test_rows_carry_a_switch_and_a_default(self):
        # | Patch | Switch | Default | What it does | -- a row that lost a cell reads as "no switch".
        for line in self.text.splitlines():
            m = ROW.match(line)
            if not m:
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            self.assertGreaterEqual(len(cells), 4, f"row for {m.group(1)} has {len(cells)} cells")
            self.assertTrue(cells[1], f"row for {m.group(1)} has an empty switch cell")
            self.assertTrue(cells[2], f"row for {m.group(1)} has an empty default cell")


class ChangelogTest(unittest.TestCase):
    """The newest patch is announced. Early patches predate the changelog's convention, so only the
    highest number is required: a merge that skips the entry is the drift this catches."""

    def test_newest_patch_is_in_the_changelog(self):
        files = sorted(p.name for p in PATCH_DIR.glob("[0-9][0-9][0-9][0-9]-*.patch"))
        self.assertTrue(files, f"no numbered patches under {PATCH_DIR}")
        changelog = Path(os.environ.get("CHANGELOG") or ROOT / "CHANGELOG.md")
        self.assertTrue(changelog.is_file(), f"no changelog at {changelog}")
        newest = files[-1]
        self.assertIn(newest, changelog.read_text(encoding="utf-8"),
                      f"the newest patch {newest} has no CHANGELOG entry")


if __name__ == "__main__":
    unittest.main()
