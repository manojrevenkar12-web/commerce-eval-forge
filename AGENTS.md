# AGENTS.md

commerce-eval-forge: an evaluation platform for a commerce foundation model (tasks, graders, calibration,
contamination checks, agent trajectories, release gates), graded against a simulated marketplace whose generator is
the answer key.

## Invariants

1. **The answer key stays in the world.** `Market.next_probs`, `utility`, `slate_value` and the trajectories'
   `claims_true` are read only by the truth (`evals/online.py`, the `truth` block in `lab/study.py`) and by the
   simulated experts. Gates see eval results, never the truth. The Hub export (`src/forge/hub/`) also reads it, to
   publish it; nothing in the platform reads the export back.
2. **Decide the measurement before the capability.** A new task needs a spec in `configs/tasks/` (grader, provenance,
   permitted use, changelog) before it can gate a release. `forge check` fails on an invalid spec.
3. **The primary metric must agree with online.** It was chosen on development quarters by rank correlation with the
   true online change. A new primary must beat it on the same check, recorded in an ADR.
4. **Contaminated results are not evidence.** Any protected case id in a candidate's manifest, or a
   protected-versus-fresh gap beyond production's, blocks the release whatever the scores say.
5. **Judges are calibrated before they gate.** An LLM judge names the expert labels it was calibrated on and passes
   the padding and plain-answer probes (`tests/test_judge_agent.py`).
6. **Same seed, same luck.** Every candidate meets the same cases, tasks and tool failures (crc32-keyed RNG).
7. **Settings live in config.** World in `configs/world.yml`, platform thresholds in `configs/platform.yml`, runs,
   candidates and designs in `configs/lab.yml`, claims in `configs/evals.yml`, tasks in `configs/tasks/`.
8. **Generated files are never edited by hand:** `README.md` (from `docs/README.template.md`),
   `web/public/data/report.json`, `reports/*.json`, and the Hub cards in `hub_build/` (from `src/forge/hub/publish.py`).
9. **Held-out runs once.** `forge heldout --confirm` writes `reports/heldout.lock`. Log every run in
   `docs/HELDOUT_LOG.md`, failures included. `forge check` fails if a decision file changes after the lock.

## Commands

```bash
pip install -e ".[dev]"
pytest -q && ruff check src tests
forge dev && forge report && forge check
forge hub build                      # then `hf auth login` and `forge hub push --namespace <user>`
cd web && npm ci && npm run fixture && npx tsc -b && npm test && npm run build
```

## Conventions

- Python 3.11+, ruff, line length 120; tests in `tests/`, one file per area.
- Frontend: feature folders under `web/src/features`, tokens in `web/src/shared/theme.css`, every view handles
  loading, error and empty states, motion respects reduced motion; colours mean the outcome of a release decision.
- Hub: `src/forge/hub/` exports only; it is not a decision file (`lab/lock.py`). Credentials come from
  `hf auth login` on the publisher's machine, never from this repo.
- Commits: plain imperative subject; author Manoj Kumar Prakash.
