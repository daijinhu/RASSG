from __future__ import annotations

def require_torch():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - exercised only without train extra
        raise RuntimeError(
            "PyTorch is required; run `uv sync --extra train --extra dev`"
        ) from error
    return torch
