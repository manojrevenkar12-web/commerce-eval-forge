# Held-out log

Every run of `forge heldout --confirm` is recorded here, failures included. The claims in `configs/evals.yml` were
committed before the first entry.

## Run 1 — 6 December 2026, quarters 101–105

Ran once with `forge heldout --confirm` after the claims were committed (commit "Add the evaluation platform, the
marketplace that grades it and the development results"). Four candidate kinds appeared for the first time: a wider
model trained longest, a near-duplicate leak, a model trained on frequent users only, and a 4-bit quantized
checkpoint. **15 of 17 claims held.**

### What held

- The platform made 99% of 105 ship/block calls right against 72% for a single-number leaderboard. It shipped 0.2
  regressions a quarter against 5.6 (one `city_drop_800` release in one quarter, where the Curitiba slice was not
  significant).
- No conversion lost to shipped candidates; the leaderboard lost 3.54pp a quarter, summed over its shipped
  regressions.
- The near-duplicate leak, invisible to the manifest by construction, was caught by the behavioural check in 5 of 5
  quarters, with 0 false flags on 95 clean candidates.
- The calibrated judge reached AUROC 0.95 and kappa 0.85 against expert labels (raw judge: 0.74 and 0.36).
- The unseen quantized and frequent-users-only checkpoints were true wins and were shipped.

### What failed

**discovery_predicts_online (0.58 against 0.6) and offline_beats_small_ab (0.58 against 0.61).** Both claims pooled
every candidate, including the two that saw the test answers. Their offline gains are inflated by design and their
true online change is negative, so ten points sit far from the line. Recomputed on the clean candidates, the ones the
platform scores after its contamination check, the correlations are 0.95 for discovery, 0.85 for all-order recall
and 0.52 for the 600-user A/B test. Development showed the same pattern (0.96 against 0.60). The mistake was in how
I wrote the claim, not in the metric: an agreement claim should exclude results the platform has already ruled
inadmissible. The README now reports both numbers. The failed claims stay as written.

### Not changed

The locked files were not edited after the run. `src/forge/lab/report.py` and the README template, which are not
decision files, gained the clean-candidate agreement so readers see both.
