<div align="center">

# ROBUST-TokCom

**Robust image token communication over packet-erasure channels**

[Architecture](#architecture) · [Results](#results) · [Test](#test) · [Train](#train)

If you think it's useful, please give it a star. Thank you!

</div>

16 × 16 DGDR tokenizer · matched ETR · joint fine-tuning · classic CDIR / APIR

## Architecture

![STTC system model from the manuscript, Fig. 3](assets/fig3.jpeg)

DGDR uses a VQGAN-based image codec; ETR follows MAGE-style masked token prediction.
The tokenizer and receiver are jointly optimized. Classic CDIR and APIR are two
inference policies for the same released model.

## Results

### Image reconstruction

![Reconstruction comparison from the manuscript, Fig. 10](assets/fig10.png)

Kodak example at 20/40/60% erasure: without ETR, stage-wise training,
and joint training. Recovery uses classic CDIR, five rounds; scores are DISTS ↓ / CLIP-I ↑.

### Recovery performance

<table>
  <tr>
    <td width="50%" align="center"><b>DISTS ↓</b><br><img src="assets/fig11a.png" width="100%" alt="DISTS versus packet erasure rate"></td>
    <td width="50%" align="center"><b>CLIP-I ↑</b><br><img src="assets/fig11b.png" width="100%" alt="CLIP-I versus packet erasure rate"></td>
  </tr>
</table>

Kodak, 256 × 256. Ours / VQ-DeepSC / Seb use **0.0391 / 0.6641 / 0.0508 bpp**,
respectively; this is not an equal-rate comparison. The figures and default
evaluation cover 0/20/40/60% erasure.

### Source rate–perceptual performance

<table>
  <tr><th width="50%">ImageNet</th><th width="50%">Kodak</th></tr>
  <tr>
    <td><img src="assets/fig8a.png" width="100%" alt="ImageNet: LPIPS versus bpp"></td>
    <td><img src="assets/fig8d.png" width="100%" alt="Kodak: LPIPS versus bpp"></td>
  </tr>
  <tr>
    <td><img src="assets/fig8b.png" width="100%" alt="ImageNet: DISTS versus bpp"></td>
    <td><img src="assets/fig8e.png" width="100%" alt="Kodak: DISTS versus bpp"></td>
  </tr>
  <tr>
    <td><img src="assets/fig8c.png" width="100%" alt="ImageNet: CLIP-I versus bpp"></td>
    <td><img src="assets/fig8f.png" width="100%" alt="Kodak: CLIP-I versus bpp"></td>
  </tr>
</table>

Error-free reconstruction at three source rates, with / without DA, compared with
BPG and learned compression. Each row shows the same metric on both datasets.
The figures are the manuscript's MATLAB exports; the released checkpoint is the **16 × 16** operating point.

## Setup

Reference environment: **Python 3.9, PyTorch 1.10.1, CUDA 11.1** (Linux).

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

Download **tokenizer.pth**, **etr.pth** and **pair.json** from
[Google Drive](https://drive.google.com/drive/folders/1UmOHvqfe3PFR9Ef1eBnTdRfJkUJeZgDv).
The folder currently requires access from the owner; public sharing is not enabled.

The pair is jointly optimized, with **K = 1024**, **256 × 256** input and
**0.0390625 bpp** token payload. Keep the two checkpoints paired.

## Test

Place the 24 Kodak images directly in `path/to/kodak/`. Run from the repository root:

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

Add `--limit 1` for a quick check, or use `--rates 0` for clean reconstruction only.
Defaults: four erasure rates **0/20/40/60%**, classic CDIR + APIR, five rounds.

### Expected output

Example progress for the full 24-image run:

~~~json
{"images": 24, "total": 24, "records": 192}
{"metrics": 192, "total": 192}
~~~

~~~text
path/to/results/
├── reference/            # Resized 256 × 256 reference images
├── classic/pe020/        # Reconstructions grouped by policy and erasure rate
├── apir/pe020/
├── tokens/               # Source/recovered IDs and erasure masks
├── records.csv           # Per-image reconstruction records
├── metrics.csv           # LPIPS, DISTS, CLIP-I, MS-SSIM and PSNR
├── summary.json          # Mean metrics by policy and erasure rate
└── protocol.json         # Input/model identities and settings
~~~

The reported bpp counts fixed-length token payload only. CLIP-I is image–image
cosine similarity, not classification accuracy. Existing output folders are not overwritten.

## Train

Joint fine-tuning updates both DGDR and ETR. Training uses one hard-token recovery
pass and straight-through gradients; **APIR is used only at inference**.
No clean-anchor model is used.

Create `path/to/imagenet_train.txt` with one image path per line (absolute, or
relative to that list). The reference budget is **50,000 images × 2 epochs**,
batch size **2**, accumulation **4**: **12,500 optimizer steps**.

~~~bash
python -m train.joint \
  --tokenizer path/to/tokenizer.pth \
  --etr path/to/etr.pth \
  --manifest path/to/pair.json \
  --image-list path/to/imagenet_train.txt \
  --out path/to/joint_run \
  --expected-images 50000 --epochs 2 --batch-size 2 --accum 4
~~~

Use `--audit-only` with a fresh output folder to check train/inference alignment,
discrete decoding and gradients before training. Use `--max-steps 1` for a bounded
optimizer smoke test. Both still require a valid image list and paired weights.

Training samples erasure rates **40/60/80%**. Learning rates are **2.5e-5** for ETR,
**1e-7** for the source encoder/quantizer, and **1e-8** for the source decoder.
The loss and settings follow the archived 16 × 16 joint experiment.

Outputs: `train_log.jsonl`, `protocol.json`, `checkpoint-last.pth`, and a matched
`tokenizer.pth` / `etr.pth` / `pair.json` that can be passed directly to `test.evaluate`.
A full run ends with `TRAINING_COMPLETE`; a smoke run ends with `PROBE_COMPLETE`.

**Scope:** the download contains final joint weights. Training from them continues
fine-tuning; it does **not** reproduce the original training run from its stage-wise
initialization. The original initialization pair and exact training subset are not
included. This entry point is not source pretraining from scratch.

### Code checks

~~~bash
python -m unittest test.test_recovery test.test_training
~~~

These small CPU tests check code behavior, not the paper's reconstruction scores.

## References

The code is implemented based on [VQGAN](https://github.com/CompVis/taming-transformers)
and [MAGE](https://github.com/LTH14/mage). We thank the contributors for their great work!

See [THIRD_PARTY.md](THIRD_PARTY.md) for attribution and licenses.
