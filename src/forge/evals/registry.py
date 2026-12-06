"""Versioned task specs (configs/tasks/*.yml): what each eval measures, how it is graded, where its data came from and
what the data may be used for. Every eval run records the task version, a hash of its cases and of the settings."""
from __future__ import annotations

import hashlib
import json
from functools import cache

import yaml

from ..paths import CONFIG

REQUIRED = ("id", "version", "owner", "kind", "description", "dataset", "grader", "provenance", "permitted_use",
            "privacy", "protected", "changelog")
KINDS = {"next_order", "agent", "judge"}
GRADERS = {"programmatic", "outcome", "llm_judge"}
USES = {"model_eval", "release_gate", "public_mirror", "contamination_check"}


@cache
def tasks() -> dict[str, dict]:
    out = {}
    for p in sorted((CONFIG / "tasks").glob("*.yml")):
        spec = yaml.safe_load(p.read_text(encoding="utf-8"))
        out[spec["id"]] = spec
    return out


def validate(spec: dict) -> list[str]:
    errs = [f"missing {k}" for k in REQUIRED if k not in spec]
    if errs:
        return errs
    if spec["kind"] not in KINDS:
        errs.append(f"unknown kind {spec['kind']}")
    if spec["grader"].get("type") not in GRADERS:
        errs.append(f"unknown grader {spec['grader'].get('type')}")
    if not set(spec["permitted_use"]) <= USES:
        errs.append(f"unknown use {sorted(set(spec['permitted_use']) - USES)}")
    if "public_mirror" in spec["permitted_use"] and spec["privacy"].get("user_ids") != "pseudonymised":
        errs.append("public mirror needs pseudonymised user ids")
    if spec["grader"]["type"] == "llm_judge" and "calibrated_on" not in spec["grader"]:
        errs.append("an LLM judge must name the labels it is calibrated on")
    if len(spec["changelog"]) < 1:
        errs.append("changelog is empty")
    return errs


def permitted(task_id: str, use: str) -> bool:
    return use in tasks()[task_id]["permitted_use"]


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def run_record(task_id: str, case_ids: list, candidate: str, settings: dict) -> dict:
    t = tasks()[task_id]
    return {"task": task_id, "version": t["version"], "cases": len(case_ids), "dataset": digest(case_ids),
            "candidate": candidate, "settings": digest(settings)}
