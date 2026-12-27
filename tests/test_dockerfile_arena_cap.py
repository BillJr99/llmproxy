"""Step 1 follow-up (llmproxy-memory-1227): the image caps glibc arenas.

The brief-2 measurement showed per-thread arenas own most of worker growth,
and MALLOC_ARENA_MAX=2 saves tens of MiB with no throughput change. This
guards the Dockerfile setting so a later edit cannot silently drop it.
"""

from __future__ import annotations

import re
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parents[1] / "Dockerfile"


def test_dockerfile_caps_malloc_arenas():
    text = DOCKERFILE.read_text()
    assert re.search(r"(?m)^ENV\s+MALLOC_ARENA_MAX=2\s*$", text), (
        "Dockerfile must set MALLOC_ARENA_MAX=2 (brief-2: arenas own the "
        "worker); see README Statefulness"
    )
