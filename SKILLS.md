# SKILLS.md

Repeatable tasks in this repository.

## Add an evaluation

1. Write the spec in `configs/tasks/<id>.yml`: kind, dataset, grader, provenance, permitted use, privacy, changelog.
2. Build its cases or tasks in `src/forge/evals/` and score them per case, so `paired_diff` can bootstrap them.
3. Check it separates models: run `forge dev` and look at the IRT report (saturated, out of reach, flat cases).
4. Check it agrees with online before it gates anything: add it to `agreement` in `lab/study.py`.

## Calibrate a new LLM judge

1. Collect expert labels on trajectories pooled across candidates (`judge.expert_labels`).
2. Report AUROC and kappa on held-back labels, and run `judge.probes`: padding, plain correct answers, padded wrong
   answers.
3. Only a judge that passes the probes may replace `calibrated` in `configs/lab.yml`.

## Add a release candidate kind

1. Add a run to `runs` in `configs/lab.yml` (data mixture, size, steps) or a change on a checkpoint.
2. Add it to `candidates`, or to `heldout_only` if the platform must meet it unseen.
3. Note what changed in `CANDIDATE_NOTES` in `src/forge/lab/report.py`.

## Publish a mirror set

1. Only tasks whose spec permits `public_mirror` (`registry.permitted`).
2. Keep the mirror's ranking of candidates close to the private suite's (`agreement.mirror_vs_private`).

## Add a claim

1. Add a check to `configs/evals.yml` with `id`, `owner`, `claim`, `metric` (dotted path into the report), `op`,
   and `value` or `compare`. Only before the held-out run.

## Refresh the console screenshots

1. `forge report && cd web && npm run fixture && npm run build && npx vite preview --port 4193`.
2. Capture `docs/screenshots/overview.png` at 1280 px wide, and one shot per section.

## Publish to the Hugging Face Hub

1. `forge hub build`: writes `hub_build/dataset`, `hub_build/model`, `hub_build/space` and `reports/hub.json`, then
   `forge report` to refresh the README section.
2. Check the cards (`hub_build/*/README.md`) and run the Space locally:
   `cd hub_build/space && DATASET_ID=../dataset python app.py`.
3. `hf auth login` with a write token, then `forge hub push --namespace <user>` (add `--private` to review first).
4. A new dataset column goes in `features()` and the card in `publish.py`, with a test in `tests/test_hub.py`.
