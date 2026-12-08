# 5. Publish the answer key on the Hugging Face Hub

Status: accepted

## Context
Offline recommender benchmarks record what a user did once. They cannot say how likely that order was, or what a
model change would have done online, so a new offline metric can't be checked against the thing it stands for. This
study has that truth for every case and every release candidate.

## Decision
`forge hub build` exports the marketplace, the exact next-order distributions and the release decisions as a dataset
(`datasets`, parquet, one config per table), the production model with `PyTorchModelHubMixin`, and a Gradio Space
that scores any offline number against the truth. `forge hub push` uploads them with the publisher's own token.

The export reads the world's truth, which invariant 1 otherwise keeps away from everything but the truth and the
experts. That is acceptable because nothing in the platform reads the export back. For the same reason
`src/forge/hub/` is not a decision file for the held-out lock.

## Consequences
Anyone can test an evaluation method against a known truth without running this repo. The dataset is simulated, and
its card says so first. Agreement in the card is shown with and without the candidates that saw the test answers,
because a contaminated test set and a small A/B test fail in opposite ways.
