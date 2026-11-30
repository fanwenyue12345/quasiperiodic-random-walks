import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "aggregate_increment_msd.py"


class AggregateIncrementMsdTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.outdir = self.root / "merged"

    def write(self, name, content):
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def aggregate(self, *options):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(self.root / "*.dat"),
             "--outdir", str(self.outdir), *options],
            capture_output=True, text=True, check=False,
        )

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_sweep_batches_are_averaged_then_cleaned(self):
        first = self.write("ref-sweepLP-L32-p0.5_1.dat", "1 1 0\n2 2 0\n")
        second = self.write("ref-sweepLP-L32-p0.5_2.dat", "1 1 0\n2 6 0\n")

        result = self.aggregate("--cleanup-dat")

        self.assert_success(result)
        np.testing.assert_array_equal(
            np.loadtxt(self.outdir / "MSD_confined_M32_p0.500.txt"),
            [[1, 1], [2, 4]],
        )
        self.assertFalse(first.exists())
        self.assertFalse(second.exists())

    def test_cleanup_preserves_failed_batches(self):
        good = self.write("inc-lattice-32-32-0.5-batch1.dat", "1 1 0\n2 2 0\n")
        bad = self.write("inc-lattice-32-32-0.5-batch2.dat", "corrupt data\n")

        result = self.aggregate("--cleanup-dat")

        self.assert_success(result)
        self.assertFalse(good.exists())
        self.assertTrue(bad.exists())
        np.testing.assert_array_equal(
            np.loadtxt(self.outdir / "MSD_confined_M32_p0.500.txt"),
            [[1, 1], [2, 2]],
        )

    def test_nonfinite_and_partly_malformed_batches_are_preserved(self):
        good = self.write("inc-lattice-32-32-0.5-batch1.dat", "1 1 0\n2 2 0\n")
        invalid = [
            self.write("inc-lattice-32-32-0.5-batch2.dat", "1 nan 0\n2 2 0\n"),
            self.write("inc-lattice-32-32-0.5-batch3.dat", "1 1 0\n2 inf 0\n"),
            self.write("inc-lattice-32-32-0.5-batch4.dat", "1 1 0\ncorrupt\n2 2 0\n"),
        ]

        result = self.aggregate("--cleanup-dat")

        self.assert_success(result)
        self.assertFalse(good.exists())
        for path in invalid:
            self.assertTrue(path.exists(), path.name)
        np.testing.assert_array_equal(
            np.loadtxt(self.outdir / "MSD_confined_M32_p0.500.txt"),
            [[1, 1], [2, 2]],
        )

    def test_gs_files_are_never_merged_or_deleted(self):
        self.write("ref-sweepLP-L32-p0.5_1.dat", "1 1 0\n2 2 0\n")
        gs_files = [
            self.write("ref-sweepLP-L32-p0.5_1.gs_x.dat", "1 123 0 0 0 0 0 0 0 0 0\n"),
            self.write("ref-sweepLP-L32-p0.5_1.gs_y.dat", "1 456 0 0 0 0 0 0 0 0 0\n"),
        ]

        result = self.aggregate("--cleanup-dat")

        self.assert_success(result)
        for path in gs_files:
            self.assertTrue(path.exists())
        self.assertEqual(result.stderr, "")
        np.testing.assert_array_equal(
            np.loadtxt(self.outdir / "MSD_confined_M32_p0.500.txt"),
            [[1, 1], [2, 2]],
        )

    def test_unequal_time_grids_preserve_all_originals(self):
        first = self.write("inc-lattice-32-32-0.5-batch1.dat", "1 1 0\n2 2 0\n")
        second = self.write("inc-lattice-32-32-0.5-batch2.dat", "1 1 0\n3 3 0\n")

        result = self.aggregate("--cleanup-dat")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("时间网格不一致", result.stderr)
        self.assertTrue(first.exists())
        self.assertTrue(second.exists())
        self.assertFalse((self.outdir / "MSD_confined_M32_p0.500.txt").exists())

    def test_probability_filename_collision_preserves_originals_without_outputs(self):
        first = self.write("ref-sweepLP-L32-p0.5001_1.dat", "1 1 0\n2 2 0\n")
        second = self.write("ref-sweepLP-L32-p0.5002_1.dat", "1 1 0\n2 6 0\n")

        result = self.aggregate("--cleanup-dat")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("覆盖冲突", result.stderr)
        self.assertTrue(first.exists())
        self.assertTrue(second.exists())
        self.assertEqual(list(self.outdir.glob("*.txt")), [])

    def test_rectangle_filename_collision_preserves_originals_without_outputs(self):
        first = self.write("inc-lattice-32-16-0.5-batch1.dat", "1 1 0\n2 2 0\n")
        second = self.write("inc-lattice-32-32-0.5-batch1.dat", "1 1 0\n2 6 0\n")

        result = self.aggregate("--cleanup-dat")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("覆盖冲突", result.stderr)
        self.assertTrue(first.exists())
        self.assertTrue(second.exists())
        self.assertEqual(list(self.outdir.glob("*.txt")), [])

    def test_legacy_walker_format_remains_supported(self):
        self.write("lattice-32-32-0.5-1-1.dat", "1 1 0\n2 2 0\n")
        self.write("lattice-32-32-0.5-1-2.dat", "1 1 0\n2 6 0\n")

        result = self.aggregate()

        self.assert_success(result)
        np.testing.assert_array_equal(
            np.loadtxt(self.outdir / "MSD_confined_M32_p0.500.txt"),
            [[1, 1], [2, 4]],
        )


if __name__ == "__main__":
    unittest.main()
