"""Loads the YAML settings. Code holds no numbers that describe the world, the candidates, the platform or the lab."""
from __future__ import annotations

import copy
from functools import cache

import yaml

from .paths import CONFIG


@cache
def _load(name: str) -> dict:
    return yaml.safe_load((CONFIG / f"{name}.yml").read_text(encoding="utf-8"))


def world() -> dict:
    return copy.deepcopy(_load("world"))


def platform() -> dict:
    return copy.deepcopy(_load("platform"))


def lab() -> dict:
    return copy.deepcopy(_load("lab"))


def evals() -> dict:
    return copy.deepcopy(_load("evals"))
