"""Metric-export contract tests using small stand-ins; no model download needed."""
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor


class Distance:
    def cpu(self):
        return self

    def eval(self):
        return self

    def __call__(self, first, second):
        return (first - second).abs().mean()


class ImageFeatures:
    def float(self):
        return self

    def eval(self):
        return self

    def encode_image(self, images):
        means = images.mean(dim=(2, 3))
        return torch.cat((means, torch.ones(len(images), 1)), dim=1)


class MetricExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        Image.new("RGB", (256, 256), (128, 96, 64)).save(self.run / "reference.png")
        Image.new("RGB", (256, 256), (96, 64, 32)).save(self.run / "reconstruction.png")
        self.fields = ["image", "policy", "pe", "reference", "reconstruction"]
        self.rows = [dict(image="sample.png", policy=policy, pe="20",
                          reference="reference.png", reconstruction="reconstruction.png")
                     for policy in ("classic", "apir")]
        self.write_records()
        (self.run / "COMPLETE").write_text("{}")

        dependencies = {name: types.ModuleType(name) for name in ("lpips", "pyiqa", "clip")}
        dependencies["lpips"].LPIPS = lambda **kwargs: Distance()
        dependencies["pyiqa"].create_metric = lambda *args, **kwargs: Distance()
        dependencies["clip"].load = lambda *args, **kwargs: (ImageFeatures(), to_tensor)
        spec = importlib.util.spec_from_file_location("metrics_under_test", Path(__file__).with_name("metrics.py"))
        self.metrics = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, dependencies):
            spec.loader.exec_module(self.metrics)

    def write_records(self):
        with (self.run / "records.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.fields)
            writer.writeheader()
            writer.writerows(self.rows)

    def execute(self):
        with patch.object(sys, "argv", ["metrics", "--run", str(self.run)]), redirect_stdout(io.StringIO()):
            self.metrics.main()

    def test_exports_exact_metric_fields_and_keeps_images(self):
        names = ("lpips", "dists", "clip_i_cosine")
        self.assertEqual(self.metrics.NAMES, names)
        before = {p.name: p.read_bytes() for p in self.run.glob("*.png")}
        self.execute()
        with (self.run / "metrics.csv").open() as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, self.fields + list(names))
            rows = list(reader)
        self.assertEqual(len(rows), 2)
        summary = json.loads((self.run / "summary.json").read_text())
        for row in rows:
            means = summary[row["policy"]][row["pe"]]
            self.assertEqual(set(means), set(names))
            for name in names:
                self.assertEqual(means[name], float(row[name]))
        complete = json.loads((self.run / "METRICS_COMPLETE").read_text())
        self.assertEqual(complete, dict(rows=2, metrics=list(names)))
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.run.glob("*.png")})

    def test_identical_images_have_finite_scores(self):
        for row in self.rows:
            row["reconstruction"] = "reference.png"
        self.write_records()
        self.execute()
        summary = json.loads((self.run / "summary.json").read_text())
        for rates in summary.values():
            scores = rates["20"]
            self.assertEqual(scores["lpips"], 0)
            self.assertEqual(scores["dists"], 0)
            self.assertAlmostEqual(scores["clip_i_cosine"], 1, places=5)

    def test_requires_complete_reconstructions(self):
        (self.run / "COMPLETE").unlink()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.execute()

    def test_existing_metrics_are_preserved(self):
        target = self.run / "metrics.csv"
        target.write_text("existing results")
        with self.assertRaises(FileExistsError):
            self.execute()
        self.assertEqual(target.read_text(), "existing results")

    def test_empty_records_fail(self):
        self.rows = []
        self.write_records()
        with self.assertRaisesRegex(ValueError, "No reconstruction records"):
            self.execute()

    def test_failed_identity_does_not_mark_complete(self):
        class InvalidDistance(Distance):
            def __call__(self, first, second):
                return torch.tensor(float("nan"))
        self.metrics.lpips.LPIPS = lambda **kwargs: InvalidDistance()
        with self.assertRaisesRegex(RuntimeError, "identity check failed"):
            self.execute()
        self.assertFalse((self.run / "METRICS_COMPLETE").exists())


if __name__ == "__main__":
    unittest.main()
