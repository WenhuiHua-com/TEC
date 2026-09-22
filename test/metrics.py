"""Compute five image metrics from the exact 8-bit PNG inference outputs."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
import lpips
import pyiqa
import clip
from pytorch_msssim import ms_ssim

NAMES = ("lpips", "dists", "clip_i_cosine", "ms_ssim", "psnr")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if not (args.run / "COMPLETE").is_file():
        raise RuntimeError("The reconstruction run is incomplete")
    if (args.run / "metrics.csv").exists():
        raise FileExistsError("Refusing to overwrite existing metrics")
    torch.set_num_threads(2)
    perceptual = lpips.LPIPS(net="alex", version="0.1").cpu().eval()
    structure = pyiqa.create_metric("dists", device="cpu").eval()
    semantic, preprocess = clip.load("ViT-B/32", device="cpu", jit=False)
    semantic = semantic.float().eval()

    def read(path):
        with Image.open(path) as image:
            if image.size != (256, 256):
                raise ValueError("Expected saved 256x256 evaluation images")
            image = image.convert("RGB")
            return to_tensor(image).unsqueeze(0), preprocess(image).unsqueeze(0)

    def scores(ref, rec):
        features = semantic.encode_image(torch.cat((ref[1], rec[1]))).float()
        features = features / features.norm(dim=-1, keepdim=True)
        mse = (ref[0] - rec[0]).square().mean()
        return dict(lpips=float(perceptual(ref[0] * 2 - 1, rec[0] * 2 - 1)),
                    dists=float(structure(rec[0], ref[0])),
                    ms_ssim=float(ms_ssim(ref[0], rec[0], data_range=1.0, size_average=True)),
                    psnr=float(-10 * torch.log10(mse)) if float(mse) > 0 else float("inf"),
                    clip_i_cosine=float((features[0] * features[1]).sum()))

    rows = list(csv.DictReader((args.run / "records.csv").open()))
    if not rows:
        raise ValueError("No reconstruction records")
    reference_cache = {}
    with torch.no_grad(), (args.run / "metrics.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) + list(NAMES))
        writer.writeheader()
        for index, row in enumerate(rows):
            ref_path = args.run / row["reference"]
            if row["reference"] not in reference_cache:
                reference_cache[row["reference"]] = read(ref_path)
            ref = reference_cache[row["reference"]]
            if index == 0:
                identity = scores(ref, ref)
                if not (abs(identity["lpips"]) < 1e-5 and abs(identity["dists"]) < 1e-5
                        and abs(identity["ms_ssim"] - 1) < 1e-5 and abs(identity["clip_i_cosine"] - 1) < 1e-5):
                    raise RuntimeError("Metric identity check failed")
            values = scores(ref, read(args.run / row["reconstruction"]))
            if not all(math.isfinite(v) for v in values.values()):
                raise RuntimeError("A metric is nonfinite; inspect the images")
            row.update(values)
            writer.writerow(row)
            stream.flush()
            print(json.dumps(dict(metrics=index + 1, total=len(rows))), flush=True)
    summary = {}
    for policy in sorted({r["policy"] for r in rows}):
        summary[policy] = {}
        for rate in sorted({r["pe"] for r in rows}, key=int):
            group = [r for r in rows if r["policy"] == policy and r["pe"] == rate]
            summary[policy][rate] = {k: float(np.mean([r[k] for r in group])) for k in NAMES}
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.run / "METRICS_COMPLETE").write_text(json.dumps(dict(rows=len(rows), metrics=list(NAMES))) + "\n")


if __name__ == "__main__":
    main()
