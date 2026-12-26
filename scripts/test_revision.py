"""Regression checks for extracted inputs and the CO2 boundary. No course data required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile
import zlib

import numpy as np

from common.data import course_data, crc
from task3_forecasting.phases import change_units, partition


class InputTest(unittest.TestCase):
    def test_three_layouts(self):
        name = "Cluster/dataset/001.png"
        data = b"example"
        for layout in ["zip", "single", "nested"]:
            with self.subTest(layout=layout), TemporaryDirectory() as folder:
                root = Path(folder)
                source = root / "Cluster.zip"
                if layout == "zip":
                    with ZipFile(source, "w") as archive:
                        archive.writestr(name, data)
                else:
                    path = (root if layout == "single" else root / "Cluster") / name
                    path.parent.mkdir(parents=True)
                    path.write_bytes(data)
                with course_data(source) as archive:
                    self.assertEqual(archive.namelist(), [name])
                    self.assertEqual(crc(archive, name), zlib.crc32(data))
                    with archive.open(name) as stream:
                        self.assertEqual(stream.read(), data)

    def test_archive_precedence(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "thyroid.zip"
            source.with_suffix("").mkdir()
            with ZipFile(source, "w") as archive:
                archive.writestr("thyroid/test-set.csv", b"zip")
            with course_data(source) as archive:
                self.assertEqual(archive.read("thyroid/test-set.csv"), b"zip")


class ForecastTest(unittest.TestCase):
    def test_equal_tenths_are_tied(self):
        # Actual examples of two CO2 differences on opposite sides of float 2.4.
        np.testing.assert_array_equal(change_units([432.8, 426.2], [435.2, 428.6]), [24, 24])

    def test_fit_threshold_on_training_only(self):
        y = np.array([426.2, 426.2, 500., 432.8, 426.2, 432.9, 438.0])
        previous = np.array([428.6, 428.6, 300., 435.2, 428.6, 435.2, 435.2])
        split = np.array([0, 0, 1, 2, 2, 2, 2])
        threshold, rapid = partition(y, previous, split)
        self.assertEqual(threshold, 2.4)
        np.testing.assert_array_equal(rapid, [True, True, False, True])

    def test_unexpected_precision(self):
        with self.assertRaises(ValueError):
            change_units([410.01], [410.0])


if __name__ == "__main__":
    unittest.main()
