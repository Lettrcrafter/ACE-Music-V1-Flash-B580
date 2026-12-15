"""YuE2 audio geometry. Importing the coordinator must not load torch or the wheel."""

import hashlib
import json
from pathlib import Path
import sys

TAIL = 64
TILE = 128
HALO = 16


# Use the same pinned archive and digest as the CLI and desktop downloader.
_inventory = json.loads((Path(__file__).parents[2] / "data/addons.json").read_text(encoding="utf-8"))
_wheel = next(
    file
    for part in _inventory
    if part["directory"] == "yue2"
    for file in part["files"]
    if file["path"].endswith(".whl")
)
WHEEL = _wheel["path"]


def _patch_yue2_xpu() -> None:
    """Enable native Intel XPU synchronization, fused NAR SDPA, and CPU-seeded sampling in YuE2."""
    import torch
    import yue2.nar as _nar
    import yue2.sampling as _sampling

    if getattr(_sampling, "_acemusic_xpu_patched", False):
        return

    _orig_sync = _sampling.synchronize

    def _xpu_sync(device):
        dev = torch.device(device)
        if dev.type == "xpu":
            torch.xpu.synchronize(dev)
            return
        _orig_sync(device)

    class _XpuTorchShim:
        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def multinomial(input, num_samples, replacement=False, *, generator=None, out=None):
            if (
                generator is not None
                and input.device.type == "xpu"
                and generator.device.type != "xpu"
            ):
                res = torch.multinomial(
                    input.cpu(), num_samples, replacement=replacement, generator=generator
                ).to(input.device)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            return torch.multinomial(
                input, num_samples, replacement=replacement, generator=generator, out=out
            )

    _orig_nar_attn = _nar.attention

    def _xpu_nar_attn(q, k, v, *, causal=False, backend="sdpa", query_chunk_size=None):
        if query_chunk_size is None and q.device.type == "xpu" and backend != "math":
            query_chunk_size = len(q)
        return _orig_nar_attn(q, k, v, causal=causal, backend=backend, query_chunk_size=query_chunk_size)

    _sampling.synchronize = _xpu_sync
    _sampling.torch = _XpuTorchShim()
    _nar.attention = _xpu_nar_attn
    _sampling._acemusic_xpu_patched = True


def load_yue2(root):
    """Import only the official pure Python package, leaving Flash dependencies in place."""
    archive = root / WHEEL
    if hashlib.sha256(archive.read_bytes()).hexdigest() != _wheel["sha256"]:
        raise ValueError(f"Invalid {archive}. Run acemusic setup --model yue2")
    # Python can import a pure Python wheel directly. Only the package's own
    # __path__ needs to point at it after import, never the model directory.
    sys.path.insert(0, str(archive))
    try:
        import yue2

        _patch_yue2_xpu()
        return yue2
    finally:
        sys.path.pop(0)
