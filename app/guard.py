"""Abuse limits for the public Space: per-visitor sliding-window rate limit and upload caps (in memory), and clinical-value parsing."""
from __future__ import annotations

import math
import os
import threading
import time
from collections import defaultdict, deque

MAX_IMAGE_MB = float(os.getenv("MAX_IMAGE_MB", "15"))
MAX_OCT_MB = float(os.getenv("MAX_OCT_MB", "64"))
RATE_PER_HOUR = int(os.getenv("RATE_PER_HOUR", "60"))


def client_ip(request) -> str:
    """First X-Forwarded-For hop (HF Spaces sit behind a proxy), else the socket address."""
    if request is None:
        return "local"
    h = getattr(request, "headers", {}) or {}
    fwd = h.get("x-forwarded-for") if hasattr(h, "get") else None
    if fwd:
        return fwd.split(",")[0].strip()
    c = getattr(request, "client", None)
    return getattr(c, "host", None) or "unknown"


class RateLimiter:
    """At most `limit` calls per `window` seconds per key; raises ValueError with a readable message."""

    def __init__(self, limit: int = RATE_PER_HOUR, window: float = 3600.0):
        self.limit, self.window = limit, window
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        if self.limit <= 0:
            return
        now = time.time()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                wait = int(self.window - (now - q[0])) // 60 + 1
                raise ValueError(f"Rate limit reached ({self.limit} analyses per hour). Try again in {wait} min.")
            q.append(now)
            if len(self._hits) > 10_000:
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > self.window]:
                    del self._hits[k]


def check_size(path: str | None, max_mb: float, what: str) -> None:
    if path and os.path.getsize(path) > max_mb * 1024 * 1024:
        raise ValueError(f"The {what} is larger than {max_mb:g} MB.")


# Plausible range per clinical field; outside it the request is refused rather than scored.
CLIN_RANGE = {"Age": (1, 110), "Refraction sphere": (-30, 30), "Cylinder": (-15, 15), "Axis": (0, 180),
              "IOP": (1, 80), "Central corneal thickness": (350, 750), "Axial length": (15, 35)}


def parse_number(v, name=None):
    """Clinical inputs are text boxes: empty means unknown (imputed). Gradio Number boxes send 0 for an empty
    field once they are shown, which would score a missing IOP or axial length as 0."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    t = str(v).strip().replace(",", ".")
    if t == "":
        return None
    try:
        x = float(t)
    except ValueError:
        raise ValueError(f"{name or 'Clinical value'}: '{v}' is not a number. Leave it empty if unknown.") from None
    lo, hi = CLIN_RANGE.get(name, (-math.inf, math.inf))
    if not (lo <= x <= hi) or not math.isfinite(x):
        raise ValueError(f"{name}: {x:g} is outside the plausible range {lo:g} to {hi:g}. Leave it empty if unknown.")
    return x
