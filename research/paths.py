"""Where TrustVoice keeps data and model weights outside git."""

from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    """``$TRUSTVOICE_DATA_ROOT`` if set, else ``~/trustvoice-data`` (the folder the setup steps
    in docs/deployment.md create). Raw datasets and downloaded weights live here, never in git."""
    env = os.environ.get("TRUSTVOICE_DATA_ROOT")
    return Path(env) if env else Path.home() / "trustvoice-data"
