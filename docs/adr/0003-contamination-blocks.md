# 3. Contamination blocks a release

Status: accepted

## Context
Training data can contain the protected test answers, either verbatim (visible in the manifest) or as
pseudonymised near-copies (invisible to it).

## Decision
Two checks, either blocks:
- a manifest overlap with protected case ids;
- a behavioural gap: the candidate's gain over production on protected cases, minus its gain on fresh cases from a
  later period, beyond a margin with an interval.

## Consequences
A contaminated candidate must be re-trained, or re-scored on a fresh suite, before it can ship.
