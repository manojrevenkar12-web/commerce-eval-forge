# 1. The primary metric is chosen by how well it predicts online

Status: accepted

## Context
The original offline metric was top-10 recall on every next order, repeats included. Candidates tuned for repeat
orders score well on it. The homepage slate shows only places a user has not ordered from, and a repeat order goes
through "order again" whatever the model does.

## Decision
On development quarters each offline signal was ranked against the true change in homepage conversion: all-order
recall, new-restaurant discovery, IRT ability, and a 600-user-per-arm A/B test. New-restaurant discovery tracked it
best and became the primary. All-order recall stays as a regression test.

## Consequences
The primary measures what the product serves. A future primary must beat it on the same check.
