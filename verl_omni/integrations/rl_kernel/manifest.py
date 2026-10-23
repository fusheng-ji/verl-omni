# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def load_manifest(path: str | None = None) -> dict[str, Any]:
    """Load pinned SHAs for RL-Kernel and verl-omni (see rl_kernel_h3/MANIFEST.md)."""
    path = path or os.environ.get("RL_KERNEL_H3_MANIFEST", "")
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}
