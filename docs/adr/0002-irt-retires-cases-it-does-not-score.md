# 2. IRT retires cases; it does not score candidates

Status: accepted

## Context
A two-parameter IRT model fitted on a pool of earlier checkpoints, baselines and blends finds saturated,
out-of-reach and flat cases. Scoring candidates by IRT ability, weighted by that fit, ranked them worse than the
plain discovery pass rate: the pool's popularity-heavy members made popular-restaurant cases look most
discriminating.

## Decision
IRT is used to monitor and maintain the suite: retire saturated cases, keep out-of-reach ones as a hard tier,
report discrimination. Release decisions use the discovery pass rate. IRT ability stays as an ablation.

## Consequences
The calibration pool must be refreshed as models improve. IRT ability can be revisited once the pool spans the
abilities of current candidates.
