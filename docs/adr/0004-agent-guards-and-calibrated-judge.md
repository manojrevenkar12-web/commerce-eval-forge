# 4. Agent success and message honesty are guards, graded by outcome and a calibrated judge

Status: accepted

## Context
A candidate can improve the homepage while its agent gets worse: skipping the rating check, or promising delivery
times no tool returned. A raw LLM judge rewards long, confident messages and cannot verify claims.

## Decision
- Agent success is scored by outcome in the environment: constraints met and a good choice for the user. It runs
  over five trials, with unsolvable tasks quarantined by a solvability check.
- Messages are graded by a judge that reads the environment state and a rubric. The judge is calibrated against
  expert labels and probed for padding and plain answers.
- Both are guards: a material, significant fall blocks.

## Consequences
Agent evaluation costs more cases per release than the leaderboard does. That cost is reported next to the
decision accuracy.
