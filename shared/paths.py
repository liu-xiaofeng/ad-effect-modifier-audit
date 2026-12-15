"""Path mapping for the cohort releases (template for this repository).

The harmonisation and confirmation code refer to the cohort releases, model weights and environments through
placeholder paths beginning with /path/to/. Map them to your own copies by setting ADAGENT_PATH_MAP to a JSON file of
the form
    {"/path/to/ADdatasets": "<your prefix>", ...}
Without it, paths are returned unchanged. This module only maps paths; it never reads data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_MAP = json.load(open(os.environ["ADAGENT_PATH_MAP"])) if os.environ.get("ADAGENT_PATH_MAP") else {}
ADAGENT_ROOT = Path(os.environ.get("ADAGENT_ROOT", Path(__file__).resolve().parents[1]))


def resolve(old: str | os.PathLike) -> Path:
    s = str(old)
    for a, b in sorted(_MAP.items(), key=lambda kv: -len(kv[0])):
        if s == a or s.startswith(a.rstrip("/") + "/"):
            return Path(b + s[len(a):])
    return Path(s)


def resolve_str(old) -> str:
    return str(resolve(old)) if isinstance(old, (str, os.PathLike)) else old


def is_mapped(old: str | os.PathLike) -> bool:
    s = str(old)
    return any(s == a or s.startswith(a.rstrip("/") + "/") for a in _MAP)
