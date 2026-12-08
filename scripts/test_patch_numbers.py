"""Each engine patch number names exactly one patch.

Adapted from MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104's scripts/tests/patch-numbers.sh
(commit e9153a4, "Issues 15-17: a check that each patch number names one patch"). The GLM
check guards patches/engine; here the numbered patches live in zig/patches. A duplicate
number silently reorders the image build (patches apply in filename order) and makes
"patch NNNN" references ambiguous — the changelog and patch headers quote numbers, so two
patches sharing one is a real hazard once the series passes 0109.

Offline: reads the folder only. Set PATCH_DIR to point it at another copy.
"""
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH_DIR = Path(os.environ.get("PATCH_DIR") or ROOT / "zig" / "patches")


class PatchNumbersTest(unittest.TestCase):
    def test_each_number_names_one_patch(self):
        self.assertTrue(list(PATCH_DIR.glob("[0-9][0-9][0-9][0-9]-*.patch")),
                        f"no numbered patches found under {PATCH_DIR}")
        by_num = {}
        for p in PATCH_DIR.glob("[0-9][0-9][0-9][0-9]-*.patch"):
            by_num.setdefault(p.name[:4], []).append(p.name)
        dup_files = {n: sorted(fs) for n, fs in by_num.items() if len(fs) > 1}
        self.assertEqual(dup_files, {}, f"duplicate patch numbers in {PATCH_DIR}: {dup_files}")

    def test_names_are_well_formed(self):
        names = sorted(p.name for p in PATCH_DIR.glob("*.patch"))
        self.assertTrue(names, f"no patches found under {PATCH_DIR}")
        for name in names:
            self.assertRegex(name, r"^[0-9]{4}-.+\.patch$", f"bad patch filename {name!r} in {PATCH_DIR}")


if __name__ == "__main__":
    unittest.main()