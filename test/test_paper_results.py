"""Check packaged paper aggregates without model or dataset dependencies."""

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import unittest


ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "results/provenance.json").read_text(encoding="utf-8"))
METHODS = {name: info["variant"] for name, info in META["methods"].items()}
ORDERS = ("high_first", "low_first")
RATES = (20, 40, 60)


def table(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


class PaperResultsTest(unittest.TestCase):
    def test_file_identities_and_counts(self):
        self.assertIn("results/*.csv -text", (ROOT / ".gitattributes").read_text(encoding="utf-8"))
        for relative, expected in META["files"].items():
            with self.subTest(file=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected)
        for relative, info in META["tables"].items():
            self.assertEqual(len(table(Path(relative).name)), info["rows"])

    def test_source_coverage_and_clean_endpoints(self):
        rows = table("source_robustness_means.csv")
        keyed = {(r["dataset"], r["variant"], r["order"], float(r["requested_rate"])): r for r in rows}
        expected = {(d, v, o, e) for d in ("imagenet5000", "kodak24")
                    for v in METHODS.values() for o in ORDERS for e in (0, 0.2, 0.4, 0.6)}
        self.assertEqual(set(keyed), expected)
        self.assertEqual(len(keyed), len(rows))
        for (dataset, variant, order, rate), row in keyed.items():
            self.assertEqual(int(row["n"]), 5000 if dataset == "imagenet5000" else 24)
            for metric in ("dists", "clip_i_cosine"):
                self.assertTrue(math.isfinite(float(row[metric])))
                if rate == 0:
                    self.assertEqual(row[metric], keyed[(dataset, variant, "high_first", 0)][metric])

    def test_apir_round_coverage(self):
        rows = table("apir_round_means.csv")
        keys = {(r["method"], r["order"], int(r["erasure_percent"]), int(r["round"])) for r in rows}
        expected = {(m, o, e, t) for m in METHODS for o in ORDERS for e in RATES for t in range(1, 6)}
        self.assertEqual(keys, expected)
        self.assertEqual(len(keys), len(rows))
        for row in rows + table("apir_clean_means.csv"):
            self.assertEqual(int(row["images"]), 5000)
            for metric in ("dists", "clip_i"):
                self.assertTrue(math.isfinite(float(row[metric])))
        self.assertEqual({r["method"] for r in table("apir_clean_means.csv")}, set(METHODS))

    def test_relative_gap_definitions(self):
        clean = {r["method"]: r for r in table("apir_clean_means.csv")}
        rounds = {(r["method"], r["order"], int(r["erasure_percent"]), int(r["round"])): r
                  for r in table("apir_round_means.csv")}
        gaps = table("apir_relative_gaps.csv")
        expected = {(m, e, k) for m in METHODS for e in (0,) + RATES for k in ("dists", "clip_i")}
        self.assertEqual({(r["method"], int(r["erasure_percent"]), r["metric"]) for r in gaps}, expected)
        for row in gaps:
            method, metric, rate = row["method"], row["metric"], int(row["erasure_percent"])
            baseline = float(clean[method][metric])
            self.assertGreater(baseline, 0)
            self.assertAlmostEqual(float(row["clean_mean"]), baseline, places=12)
            means = {}
            for order, column in (("high_first", "high_mean"), ("low_first", "low_mean")):
                value = baseline if rate == 0 else float(rounds[(method, order, rate, 5)][metric])
                self.assertAlmostEqual(float(row[column]), value, places=12)
                means[order] = value
            high, low = means["high_first"], means["low_first"]
            gap = 100 * (high - low if metric == "clip_i" else low - high) / baseline
            high_loss = 100 * (baseline - high if metric == "clip_i" else high - baseline) / baseline
            low_loss = 100 * (baseline - low if metric == "clip_i" else low - baseline) / baseline
            self.assertAlmostEqual(float(row["delta_percent"]), gap, places=10)
            self.assertAlmostEqual(float(row["high_degradation_percent"]), high_loss, places=10)
            self.assertAlmostEqual(float(row["low_degradation_percent"]), low_loss, places=10)
            self.assertAlmostEqual(float(row["degradation_gap_pp"]), -gap, places=10)

    def test_signed_summary_and_image_counts(self):
        gaps = {(r["method"], r["erasure_percent"], r["metric"]): r
                for r in table("apir_relative_gaps.csv") if r["erasure_percent"] != "0"}
        summary = table("apir_delta_summary.csv")
        self.assertEqual({(r["method"], r["erasure_percent"], r["metric"]) for r in summary}, set(gaps))
        for row in summary:
            gap = gaps[(row["method"], row["erasure_percent"], row["metric"])]
            for column in ("high_mean", "low_mean"):
                self.assertAlmostEqual(float(row[column]), float(gap[column]), places=12)
            self.assertAlmostEqual(float(row["delta_mean"]), float(row["high_mean"]) - float(row["low_mean"]), places=12)
            self.assertEqual(int(row["images"]), 5000)
            self.assertEqual(sum(int(row["delta_" + sign]) for sign in ("positive", "negative", "zero")), 5000)
            self.assertGreaterEqual(float(row["delta_sd"]), 0)

    def test_rounded_readme_values(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        gaps = {(r["method"], r["metric"]): float(r["delta_percent"])
                for r in table("apir_relative_gaps.csv") if r["erasure_percent"] == "60"}
        for method in METHODS:
            self.assertIn("| {} | {:.2f} | {:.2f} |".format(method, gaps[(method, "clip_i")], gaps[(method, "dists")]), readme)
        source = {(r["dataset"], r["variant"], r["order"], float(r["requested_rate"])): float(r["dists"])
                  for r in table("source_robustness_means.csv")}
        results_readme = (ROOT / "results/README.md").read_text(encoding="utf-8")
        for dataset, label in (("imagenet5000", "ImageNet5000"), ("kodak24", "Kodak24")):
            means, widths = {}, {}
            for variant in ("ste", "dgdr"):
                means[variant] = statistics.mean(source[(dataset, variant, o, e)] for o in ORDERS for e in (0.2, 0.4, 0.6))
                widths[variant] = statistics.mean(abs(source[(dataset, variant, "high_first", e)] - source[(dataset, variant, "low_first", e)]) for e in (0.2, 0.4, 0.6))
            reduction = 100 * (1 - means["dgdr"] / means["ste"])
            narrowing = 100 * (1 - widths["dgdr"] / widths["ste"])
            self.assertIn("| {} | {:.2f} | {:.2f} |".format(label, reduction, narrowing), results_readme)

    def test_title_and_local_links(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("# " + META["paper_title"], readme)
        images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme) + re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', readme)
        local_images = [p for p in images if not p.startswith("https://")]
        retained = {"assets/fig3.jpeg", "assets/fig10.png", "assets/fig11a.png", "assets/fig11b.png"}
        retained.update("assets/fig8" + panel + ".png" for panel in "abcdef")
        self.assertEqual(set(local_images), retained | {META["overview"]["file"]})
        self.assertEqual(len(local_images), len(set(local_images)))
        for image in local_images:
            self.assertTrue((ROOT / image).is_file(), "Missing image: " + image)
        for path in (ROOT / "README.md", ROOT / "results/README.md"):
            for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if not link.startswith(("https://", "http://", "#")):
                    self.assertTrue((path.parent / link).is_file(), "Broken link: " + link)

    def test_reconstruction_and_bpp_remain_visible(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        visible_results = readme.split("<details>", 1)[0]
        self.assertIn("### Image reconstruction", visible_results)
        self.assertIn("![Kodak reconstruction comparison](assets/fig10.png)", visible_results)
        self.assertIn("### Source reconstruction versus bpp", visible_results)
        for panel in "abcdef":
            self.assertIn('src="assets/fig8' + panel + '.png"', visible_results)
        self.assertIn("Three source rates, with and without DA, compared with BPG and learned compression.", visible_results)


if __name__ == "__main__":
    unittest.main()
