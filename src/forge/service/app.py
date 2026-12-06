"""HTTP service: the task registry, paired comparisons with intervals, and judge agreement with expert labels."""
from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..config import platform
from ..evals import registry
from ..evals.judge import agreement
from ..evals.stats import paired_diff

app = FastAPI(title="commerce-eval-forge", version="0.1.0")


class Compare(BaseModel):
    candidate: list[float] = Field(description="Per-case scores of the candidate")
    production: list[float] = Field(description="Per-case scores of production on the same cases, same order")
    clusters: list[str] | None = Field(default=None, description="Optional cluster id per case (e.g. user)")


class Agreement(BaseModel):
    scores: list[float]
    labels: list[int]


@app.get("/v1/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/tasks")
def tasks() -> list[dict]:
    return [{"id": t["id"], "version": t["version"], "kind": t["kind"], "grader": t["grader"]["type"],
             "permitted_use": t["permitted_use"], "errors": registry.validate(t)} for t in registry.tasks().values()]


@app.post("/v1/compare")
def compare(body: Compare) -> dict:
    if len(body.candidate) != len(body.production) or not body.candidate:
        raise HTTPException(422, "candidate and production need the same, non-zero number of cases")
    if body.clusters is not None and len(body.clusters) != len(body.candidate):
        raise HTTPException(422, "one cluster id per case")
    P = platform()
    out = paired_diff(np.array(body.candidate), np.array(body.production),
                      None if body.clusters is None else np.array(body.clusters), P["bootstrap"], P["alpha"],
                      np.random.default_rng(0))
    out["significant_gain"] = out["lo"] > 0
    out["significant_loss"] = out["hi"] < 0
    return out


@app.post("/v1/judge/agreement")
def judge_agreement(body: Agreement) -> dict:
    labels = np.array(body.labels)
    if len(body.scores) != len(labels) or len(labels) < 4 or len(set(labels.tolist())) < 2:
        raise HTTPException(422, "need matching scores and labels, with both label values present")
    return agreement(np.array(body.scores), labels)
