<div align="center">

# ROBUST-TokCom

**Robust image token communication over packet-erasure channels**

[Architecture](#architecture) · [Results](#results) · [Quick start](#quick-start)

If you think it's useful, please give it a star. Thank you!

</div>

> **Inference-only release in preparation.** Checkpoint links and final reproduction
> checks are pending. Training code is not included.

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

![Recovery performance: DISTS versus packet erasure rate](assets/fig11a.png)

![Recovery performance: CLIP-I versus packet erasure rate](assets/fig11b.png)

Kodak, 256 × 256. Ours / VQ-DeepSC / Seb use **0.0391 / 0.6641 / 0.0508 bpp**,
respectively; this is not an equal-rate comparison. The figures and default
evaluation cover 0/20/40/60% erasure.

## Quick start

**1. Install** — reference environment: Python 3.9, PyTorch 1.10.1, CUDA 11.1.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

**2. Download the paired weights** — Google Drive links will be added here.

| File | Description | Download |
| :-- | :-- | :-- |
| tokenizer.pth | Joint-optimized DGDR, 16 × 16 grid, K = 1024 | Coming soon |
| etr.pth | Matched ETR predictor | Coming soon |
| pair.json | Configuration and checkpoint hashes | With the weights |

**3. Run** — place the 24 Kodak images directly in path/to/kodak/.
From the repository root:

~~~bash
python -m test.evaluate \
  --data path/to/kodak \
  --tokenizer path/to/tokenizer.pth \
  --etr path/to/etr.pth \
  --manifest path/to/pair.json \
  --out path/to/results

python -m test.metrics --run path/to/results
~~~

Use --limit 1 for a quick check, or --rates 0 for clean reconstruction only.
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

## References

The code is implemented based on [VQGAN](https://github.com/CompVis/taming-transformers)
and [MAGE](https://github.com/LTH14/mage). We thank the contributors for their great work!

See [THIRD_PARTY.md](THIRD_PARTY.md) for attribution and licenses.
