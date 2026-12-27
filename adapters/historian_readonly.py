"""Read-only historian seam.  Disabled by default; a site supplies `reader` behind its OT boundary.

There is deliberately no write method.  Connection details never belong in this repository.
"""
from __future__ import annotations
import os


class ReadOnlyHistorian:
    def __init__(self, reader=None):
        self.enabled = os.getenv("HISTORIAN_ENABLED", "false").lower() == "true"; self._reader = reader

    def read(self, tags):
        if not self.enabled:
            raise RuntimeError("historian adapter is disabled (HISTORIAN_ENABLED=false)")
        if self._reader is None:
            raise RuntimeError("no site reader configured")
        return self._reader(tuple(tags))
