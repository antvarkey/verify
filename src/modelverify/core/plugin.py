"""Load an object the user points at as `module:factory`. This runs their code in this process."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any


def load_factory(spec: str, method: str, what: str) -> Any:
    module, _, attr = spec.partition(":")
    if not module or not attr:
        raise ValueError(f"{what} must be given as module:factory")
    sys.path.insert(0, str(Path.cwd()))
    try:
        factory = getattr(importlib.import_module(module), attr)
    finally:
        sys.path.pop(0)
    obj = factory()
    if not callable(getattr(obj, method.split("(", maxsplit=1)[0], None)):
        raise ValueError(f"{spec} did not return an object with {method}")
    return obj
