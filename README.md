<div align="center">

# ROBUST-TokCom: Recovery-Guided Image Token Coding over Packet Erasure Channels

[![Weights](https://img.shields.io/badge/Weights-Google_Drive-4285F4?style=flat-square)](https://drive.google.com/drive/folders/1UmOHvqfe3PFR9Ef1eBnTdRfJkUJeZgDv) [![Code](https://img.shields.io/badge/Code-PyTorch-EE4C2C?style=flat-square)](#quick-start) [![Training](https://img.shields.io/badge/Training-Joint_optimization-6554C0?style=flat-square)](#train)

[Overview](#overview) · [Results](#results) · [Checkpoints](#checkpoints) · [Test](#test) · [Train](#train)

</div>

## Overview

ROBUST-TokCom combines a **DGDR image tokenizer** with **ETR token recovery** to reconstruct images from partially received tokens. APIR revises missing indices across rounds by combining successive ETR predictions.

![ROBUST-TokCom architecture](assets/fig3.png)

## Results

### Fig. 7. Source reconstruction versus bpp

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

The curves compare DGDR with and without DA against BPG and three learned codecs on 5,000 ImageNet validation images (five per class) and all 24 Kodak images.

### Fig. 8. Received-code entropy and recovery gaps

![Received-code entropy and ImageNet5000 relative recovery gaps](assets/imagenet5000_entropy_relative_gaps.png)

### Fig. 9. Recovery performance

<table>
  <tr>
    <td width="50%" align="center"><b>DISTS ↓</b><br><img src="assets/fig9a.png" width="100%" alt="Kodak recovery DISTS by configuration"></td>
    <td width="50%" align="center"><b>CLIP-I ↑</b><br><img src="assets/fig9b.png" width="100%" alt="Kodak recovery CLIP-I by configuration"></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/fig9c.png" width="100%" alt="DISTS versus ETR iterations"></td>
    <td align="center"><img src="assets/fig9d.png" width="100%" alt="CLIP-I versus ETR iterations"></td>
  </tr>
</table>

Top: **w/o ETR**, **ETR (frozen tokenizer)** and **ETR (joint fine-tuning)** on Kodak; both ETR configurations use five-round fixed-decision recovery. Bottom: 1, 3 and 5 recovery iterations for the same Ours model jointly fine-tuned with mixed erasure rates, evaluated independently on Kodak and ImageNet at 20%, 40% and 60% erasure rates with matched initial masks.

### Fig. 11. Iterative recovery policies

<table>
  <tr>
    <td width="50%" align="center"><b>DISTS ↓</b><br><img src="assets/fig11a.png" width="100%" alt="Recovery DISTS"></td>
    <td width="50%" align="center"><b>CLIP-I ↑</b><br><img src="assets/fig11b.png" width="100%" alt="Recovery CLIP-I"></td>
  </tr>
</table>

Fixed-decision recovery versus APIR on Kodak, using matched jointly fine-tuned tokenizer–ETR pairs and five recovery iterations.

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

The paper uses three training stages.

| Stage | Parameters updated | Data and learning rate |
|---|---|---|
| 1. Source-only training (Fig. 7) | Image encoder, quantizer, codebook, and image decoder | One epoch per grid on the ImageNet training set, batch size 8. The learning rate rises to `1e-6` over 1,000 updates and then decays to `1e-7`. |
| 2. ETR-only training | ETR, with the 16 × 16 DGDR codec frozen at the initialization used in the source-only experiment | Two epochs on the ImageNet training set, batch size 48. The learning rate rises to `1.875e-4` in the first epoch and decays to `1e-4` in the second. |
| 3. Joint fine-tuning | ETR and the full image codec, initialized from the stage-wise pair | Two epochs on a fixed subset of 50,000 images from the ImageNet training set, 8 images per optimizer update. Fixed learning rates are `2.5e-5` for ETR, `1e-7` for the encoder, quantization projection and codebook, and `1e-8` for the image decoder. |

The stage-wise checkpoints contain the frozen codec and the trained ETR from Stage 2. The training command below runs Stage 3 from this pair. Each training batch uses one erasure rate sampled uniformly from 40%, 60%, and 80%. APIR is used at inference.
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
