# Experiment data

This snapshot contains selected aggregate results for **ROBUST-TokCom: Recovery-Guided Representation and Probabilistic Iterative Inference Over Erasure Channels**. STE, Gumbel, Gumbel+CDP and DGDR use the common-pretrained fine-tuning comparison, not the separately trained random-initialization STE.

## Protocols

- **Test data:** 5,000 ImageNet images, five from each of 1,000 classes; 24 Kodak images for the source-only comparison. The 5,000-image frequency-calibration set is disjoint from the ImageNet test set. Both comparisons use the same locked test manifest and the same four tokenizer checkpoints.
- **Representation:** 256 × 256 RGB images, 16 × 16 tokens, a 1,024-entry codebook and 0.0390625 bpp index payload.
- **Source robustness (no ETR):** high-frequency-first and low-frequency-first erasure at nominal rates 0/20/40/60%. Erased latents are filled with the calibration-frequency-weighted codebook mean, then decoded directly. This is not iterative recovery.
- **APIR recovery:** ImageNet5000 only, each tokenizer's own Stage-wise ETR, five fixed iterations, nominal rates 20/40/60%, both erasure orders. No Joint checkpoints or best-round selection are mixed into these results. Frequency rankings are calibrated separately for each tokenizer; different methods need not erase identical positions.

## Included tables

| File | Rows | Contents |
|:--|--:|:--|
| [source_robustness_means.csv](source_robustness_means.csv) | 64 | Source-only DISTS and CLIP-I, both datasets, four methods, both orders and all four rates |
| [apir_round_means.csv](apir_round_means.csv) | 120 | Both metrics for every method, erasure order, rate and all five APIR rounds |
| [apir_clean_means.csv](apir_clean_means.csv) | 4 | Each method's own 5,000-image clean means |
| [apir_delta_summary.csv](apir_delta_summary.csv) | 24 | Final-round signed high-minus-low differences, distribution summaries and per-image sign counts |
| [apir_relative_gaps.csv](apir_relative_gaps.csv) | 32 | Final-round normalized gaps, including the zero-erasure endpoints |

The source-only table repeats the same clean result for the two order labels; these are not independent clean measurements. Its `requested_rate` is a fraction (0–0.6). APIR tables use `erasure_percent` (0–60). Metrics retain their recorded precision. `clip_i_cosine` and `clip_i` both denote image–image CLIP-I.

## Relative-gap definitions

Let C and D denote the 5,000-image mean CLIP-I and DISTS, respectively. Subscripts `high` and `low` identify the erasure order; C₀ and D₀ are each method's own clean means.

- **ΔCLIP-I (%) ↓ = 100 × (C_high − C_low) / C₀**
- **ΔDISTS (%) ↓ = 100 × (D_low − D_high) / D₀**

These are ratios of means, not averages of per-image percentages. They are the low-first minus high-first degradation-rate differences, displayed with positive orientation. No absolute-value operation is applied. Smaller gaps indicate lower erasure-order sensitivity, not necessarily higher reconstruction quality. The retained `degradation_gap_pp` column has the opposite, high-minus-low degradation orientation.

At 60% erasure:

| Method | ΔCLIP-I (%) ↓ | ΔDISTS (%) ↓ |
|:--|--:|--:|
| STE | 15.71 | 98.89 |
| Gumbel | 10.25 | 57.84 |
| Gumbel+CDP | 10.07 | 56.46 |
| DGDR | 10.54 | 58.75 |

DGDR has the highest mean absolute CLIP-I for both orders at the three tested rates, but not the smallest relative gaps. At 60% high-frequency-first erasure, STE's DISTS (0.259160) is lower than DGDR's (0.265019). All five rounds and all four methods are retained in the tables.

For the source-only comparison, mean DISTS averages both orders over the three nonzero rates. Mean envelope width averages the absolute high/low DISTS separation over those rates. DGDR versus STE gives:

| Dataset | Mean DISTS reduction (%) | Mean DISTS envelope narrowing (%) |
|:--|--:|--:|
| ImageNet5000 | 3.40 | 80.84 |
| Kodak24 | 4.05 | 72.25 |

The envelope describes these two specified erasure orders, not global best/worst bounds. The entropy panel in the [overview figure](../assets/imagenet5000_entropy_relative_gaps.png) is reused unchanged; it does not establish conditional token predictability by itself.

## Provenance and checks

[provenance.json](provenance.json) records the dataset-manifest identity, exact tokenizer/ETR checkpoint hashes, accepted experiment coverage and file hashes. The completed APIR evaluation contains 600,000 round records, 20,000 clean records and 24 original-algorithm ID/RNG equivalence checks. The tables are CPU aggregates of those recorded metrics; this repository update performs no new inference or training. Results are descriptive test-set comparisons, not multi-seed significance estimates.

Only compact aggregate tables and one existing overview image are added here. Models, dataset images, raw per-image arrays and the manuscript are not included. The existing downloadable release checkpoint pairs are unchanged; the controlled-comparison checkpoint identities are listed separately in `provenance.json`.

Check the included hashes, table coverage, normalization and rounded README values without loading models:

~~~bash
python -m unittest test.test_paper_results
~~~

This check verifies the packaged aggregates; it does not rerun GPU inference.
