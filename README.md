<div align="center">

# ROBUST-TokCom: Recovery-Guided Image Token Coding over Packet Erasure Channels

[![Weights](https://img.shields.io/badge/Weights-Google_Drive-4285F4?style=flat-square)](https://drive.google.com/drive/folders/1UmOHvqfe3PFR9Ef1eBnTdRfJkUJeZgDv) [![Code](https://img.shields.io/badge/Code-PyTorch-EE4C2C?style=flat-square)](#quick-start) [![Training](https://img.shields.io/badge/Training-Joint_optimization-6554C0?style=flat-square)](#train)

[Overview](#overview) · [Results](#results) · [Checkpoints](#checkpoints) · [Test](#test) · [Train](#train)

</div>

## Overview

ROBUST-TokCom combines a **DGDR image tokenizer** with **ETR token recovery** to reconstruct images from partially received tokens. APIR revises missing indices across rounds by combining successive ETR predictions.

## Results

The paper reports the following comparisons:

- Fig. 7 compares source reconstruction with and without DA against BPG and three learned codecs on 5,000 ImageNet validation images (five per class) and all 24 Kodak images.
- Fig. 8 reports received-code entropy and relative recovery gaps.
- Fig. 9 compares the tokenizer alone, ETR with a frozen tokenizer, and joint fine-tuning on Kodak using five fixed-decision rounds for both ETR variants. It also compares one, three, and five recovery rounds on Kodak and ImageNet at 20%, 40%, and 60% erasure with matched initial masks.
- Fig. 11 compares fixed decisions with APIR over five recovery rounds on Kodak using the same jointly fine-tuned tokenizer–ETR pairs.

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

Both use **256 × 256 images**, **16 × 16 tokens** and a **1024-entry codebook**: **0.0391 bpp** index payload. Keep files from the same stage together.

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

To fine-tune the stage-wise checkpoints, list one ImageNet training image path per line in `path/to/imagenet_train.txt` and run:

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

- Image-list paths may be absolute or relative to the list. Keep the same image list when comparing training runs.
- Add `--audit-only` to check gradients and train/test alignment before training.

~~~bash
python -m unittest test.test_recovery test.test_training test.test_metrics
~~~

</details>

## Acknowledgements

The code is implemented based on [VQGAN](https://github.com/CompVis/taming-transformers)
and [MAGE](https://github.com/LTH14/mage). We thank the contributors for their great work!

If you find this project useful, please give it a star. Thank you!
