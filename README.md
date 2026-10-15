<div align="center">

# ROBUST-TokCom: Recovery-Guided Representation and Probabilistic Iterative Inference Over Erasure Channels

[![Weights](https://img.shields.io/badge/Weights-Google_Drive-4285F4?style=flat-square)](https://drive.google.com/drive/folders/1UmOHvqfe3PFR9Ef1eBnTdRfJkUJeZgDv) [![Code](https://img.shields.io/badge/Code-PyTorch-EE4C2C?style=flat-square)](#quick-start) [![Training](https://img.shields.io/badge/Training-Joint_optimization-6554C0?style=flat-square)](#train)

[Overview](#overview) · [Results](#results) · [Checkpoints](#checkpoints) · [Test](#test) · [Train](#train)

</div>

## Overview

ROBUST-TokCom combines a **DGDR image tokenizer** with **ETR token recovery** to reconstruct images from partially received tokens.

![ROBUST-TokCom architecture](assets/fig3.jpeg)

## Results

### Image reconstruction

![Kodak reconstruction comparison](assets/fig10.png)

Kodak at 20%, 40% and 60% erasure. Scores below each image: **DISTS ↓ / CLIP-I ↑**.

### Source reconstruction versus bpp

<table>
  <tr><th width="50%">ImageNet</th><th width="50%">Kodak</th></tr>
  <tr>
    <td><img src="assets/fig8a.png" width="100%" alt="ImageNet LPIPS versus bpp"></td>
    <td><img src="assets/fig8d.png" width="100%" alt="Kodak LPIPS versus bpp"></td>
  </tr>
  <tr>
    <td><img src="assets/fig8b.png" width="100%" alt="ImageNet DISTS versus bpp"></td>
    <td><img src="assets/fig8e.png" width="100%" alt="Kodak DISTS versus bpp"></td>
  </tr>
  <tr>
    <td><img src="assets/fig8c.png" width="100%" alt="ImageNet CLIP-I versus bpp"></td>
    <td><img src="assets/fig8f.png" width="100%" alt="Kodak CLIP-I versus bpp"></td>
  </tr>
</table>

Three source rates, with and without DA, compared with BPG and learned compression.

### Source robustness and iterative recovery

The controlled comparison uses **STE, Gumbel, Gumbel+CDP and DGDR fine-tuned from the same pretrained model**. ImageNet evaluation uses **5,000 test images, five per class**, separate from the 5,000-image frequency-calibration set.

Without ETR, DGDR has **3.40% / 4.05% lower mean DISTS** than STE on ImageNet / Kodak. The mean DISTS separation between high-frequency-first and low-frequency-first erasure is **80.84% / 72.25% narrower**. These averages cover the three nonzero erasure rates and are recorded in the [source robustness table](results/source_robustness_means.csv).

With each tokenizer's matched **Stage-wise ETR**, five APIR iterations give the following relative high/low-frequency gaps at **60% erasure**:

| Method | ΔCLIP-I (%) ↓ | ΔDISTS (%) ↓ |
|:--|--:|--:|
| STE | 15.71 | 98.89 |
| Gumbel | 10.25 | 57.84 |
| Gumbel+CDP | 10.07 | 56.46 |
| DGDR | 10.54 | 58.75 |

![Received-code entropy and ImageNet5000 relative recovery gaps](assets/imagenet5000_entropy_relative_gaps.png)

The entropy panel is unchanged. Recovery gaps use each method's own clean mean: **ΔCLIP-I = 100(C_high − C_low)/C₀**, **ΔDISTS = 100(D_low − D_high)/D₀**. Smaller gaps mean less sensitivity to erasure order, not necessarily better absolute quality. DGDR has the highest mean CLIP-I for both orders at all three tested erasure rates; its relative gaps are not the smallest.

[Results, definitions and provenance](results/README.md) · [All five APIR rounds](results/apir_round_means.csv) · [Relative gaps](results/apir_relative_gaps.csv)

<details>
<summary>Additional token-recovery curves from the existing release</summary>

<table>
  <tr>
    <td width="50%" align="center"><b>DISTS ↓</b><br><img src="assets/fig11a.png" width="100%" alt="Recovery DISTS"></td>
    <td width="50%" align="center"><b>CLIP-I ↑</b><br><img src="assets/fig11b.png" width="100%" alt="Recovery CLIP-I"></td>
  </tr>
</table>

Classic CDIR and APIR on Kodak. Ours / VQ-DeepSC / Seb operate at **0.0391 / 0.6641 / 0.0508 bpp**, respectively.

</details>

## Checkpoints

Download all three files for the same stage (Google Drive access required).

| Stage | Component | Download |
|:--|:--|:--|
| Stage-wise | DGDR tokenizer | [dgdr16_stagewise.pth](https://drive.google.com/file/d/17rAo2Sz5cklVRbBqljFOrCkuOOt8TIcy/view?usp=drive_link) |
| Stage-wise | ETR | [etr16_stagewise.pth](https://drive.google.com/file/d/1YY_CtsxJbJAZmbWJN5rKeBNifMENep-z/view?usp=drive_link) |
| Stage-wise | Pair configuration | [pair16_stagewise.json](https://drive.google.com/file/d/1H0rYPlHQJqecojTjcKOi3iKqMuCCwOlu/view?usp=drive_link) |
| Joint | DGDR tokenizer | [tokenizer.pth](https://drive.google.com/file/d/1fdkdQ0IaIJcnbJlu8fARJh1gDhWlzhpT/view?usp=drive_link) |
| Joint | ETR | [etr.pth](https://drive.google.com/file/d/1ic0NJVD9mDJTGRmtUBMZkPtgkdGF89iC/view?usp=drive_link) |
| Joint | Pair configuration | [pair.json](https://drive.google.com/file/d/1CD-jTapbTPzcjzKmQs58AZJ39ymxDbM4/view?usp=drive_link) |

Both use **256 × 256 images**, **16 × 16 tokens** and a **1024-entry codebook**: **0.0390625 bpp** index payload. Keep files from the same stage together.

## Quick start

Tested with **Python 3.9 · PyTorch 1.10.1 · CUDA 11.1** on Linux.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

### Test

Place the 24 Kodak images in `path/to/kodak/`, then run from the repository root:

~~~bash
python -m test.evaluate \
  --data path/to/kodak \
  --tokenizer path/to/tokenizer.pth \
  --etr path/to/etr.pth \
  --manifest path/to/pair.json \
  --out path/to/results \
  --rates 0 20 40 60 --policies classic apir

python -m test.metrics --run path/to/results
~~~

**Output:** 192 reconstructed images, per-image `metrics.csv` and mean scores in `summary.json` (**LPIPS ↓ / DISTS ↓ / CLIP-I ↑**).
Add `--limit 1` for a quick check. To test stage-wise recovery, use the three stage-wise files from the table.

<details>
<summary>Evaluation settings and saved files</summary>

Recovery uses five iterations. The reported bpp counts token payload; CLIP-I measures image–image similarity.

~~~text
path/to/results/
├── reference/       # 256 × 256 reference images
├── classic/         # Reconstructions by erasure rate
├── apir/
├── tokens/          # Token IDs and erasure masks
├── records.csv
├── metrics.csv
├── summary.json
└── protocol.json
~~~

Use a new output directory for each run.

</details>

### Train

**Joint training code is included.** Start from the stage-wise checkpoints to optimize DGDR and ETR together.
Create `path/to/imagenet_train.txt` with one image path per line, then run:

~~~bash
python -m train.joint \
  --tokenizer path/to/dgdr16_stagewise.pth \
  --etr path/to/etr16_stagewise.pth \
  --manifest path/to/pair16_stagewise.json \
  --image-list path/to/imagenet_train.txt \
  --out path/to/joint_run \
  --expected-images 50000 --epochs 2 --batch-size 2 --accum 4
~~~

**Output:** training logs, `checkpoint-last.pth`, and a new matched `tokenizer.pth` / `etr.pth` / `pair.json` for testing.
Use `--max-steps 1` for a quick training check. A full run ends with `TRAINING_COMPLETE`.

<details>
<summary>Training settings and code checks</summary>

- Budget: 50,000 ImageNet images, 2 epochs, 12,500 optimizer updates.
- Learning rates: ETR `2.5e-5`, source encoder/quantizer `1e-7`, source decoder `1e-8`.
- Training: one recovery pass with 40/60/80% token erasure; APIR is an inference option.
- Image-list paths may be absolute or relative to the list. Keep the same image list when comparing training runs.
- Add `--audit-only` to check gradients and train/test alignment before training.

~~~bash
python -m unittest test.test_recovery test.test_training test.test_metrics
~~~

</details>

## Acknowledgements

The code is implemented based on [VQGAN](https://github.com/CompVis/taming-transformers)
and [MAGE](https://github.com/LTH14/mage). We thank the contributors for their great work!
See [THIRD_PARTY.md](THIRD_PARTY.md) for attribution and licenses.

If you find this project useful, please give it a star. Thank you!
