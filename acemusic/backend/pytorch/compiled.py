"""Optional torch.compile for the DiT and the audio decoder on CUDA and Intel XPU.

``ACEMUSIC_COMPILE=1`` runs networks through TorchInductor, which fuses the element-wise
work between matrix products and convolutions into Triton kernels. On CUDA the audio
decoder compiles by default while the DiT waits for ``ACEMUSIC_COMPILE=1``. On Intel XPU
and MUSA, TorchInductor stays opt-in via ``ACEMUSIC_COMPILE=1`` and automatically prepares
the Triton-XPU toolchain environment. ``ACEMUSIC_COMPILE=0`` turns both off.

The first use of a network compiles it; later starts read TorchInductor's cache
(``TORCHINDUCTOR_CACHE_DIR``). The output is not sample-identical to the uncompiled network.

A network that cannot be compiled (no Triton, an operator or XPU lowering the compiler
rejects) falls back to running uncompiled from then on, with one message on stderr.
"""

import os
import sys

import torch

from ...host.accelerator import ensure_xpu_triton_env, gpu_empty_cache, is_gpu_type


def _module_uses_xpu(module) -> bool:
    """Return True if any parameter or buffer of ``module`` lives on an Intel XPU device."""
    for tensor in (*module.parameters(), *module.buffers()):
        if tensor.device.type == "xpu":
            return True
    return False


def enabled(device, *, default=False):
    """Read ``ACEMUSIC_COMPILE``; ``default`` is the answer when it is unset."""
    kind = torch.device(device).type
    if not is_gpu_type(kind):
        return False
    setting = os.environ.get("ACEMUSIC_COMPILE")
    if setting is None:
        # TorchInductor's MUSA/XPU backends default off unless ACEMUSIC_COMPILE=1 asks for them.
        return default and kind == "cuda"
    if setting == "1" and kind == "xpu":
        ensure_xpu_triton_env()
    return setting == "1"


class Compiled:
    """Call ``module`` through its compiled form, or directly once compiling has failed.

    The module itself stays where it was: code that moves its parameters between the GPU
    and host memory (low-VRAM mode) keeps working on the original object, and the compiled
    form reads the parameters at every call.
    """

    def __init__(self, module, name, *, dynamic, backend=None, mode=None):
        self.module = module
        self.name = name
        self.fallback_reason: str | None = None
        if isinstance(module, torch.nn.Module) and _module_uses_xpu(module):
            ensure_xpu_triton_env()
        # dynamic=True compiles once for every sequence length; False for one fixed shape.
        kwargs = {"dynamic": dynamic}
        if backend is not None:
            kwargs["backend"] = backend
        if mode is not None:
            kwargs["mode"] = mode
        try:
            self.fast = torch.compile(module, **kwargs)
        except Exception as error:
            self._disable(error)

    @property
    def is_compiled(self) -> bool:
        """Whether the compiled callable is still active (has not fallen back to eager)."""
        return self.fast is not None

    def _disable(self, error: Exception) -> None:
        self.fast = None
        reason = str(error).strip().splitlines()[0][:300] if str(error).strip() else type(error).__name__
        self.fallback_reason = f"{type(error).__name__}: {reason}"
        print(
            f"ACEMUSIC_COMPILE: the {self.name} runs uncompiled ({self.fallback_reason})",
            file=sys.stderr,
            flush=True,
        )

    def __call__(self, *args, **kwargs):
        if self.fast is None:
            return self.module(*args, **kwargs)
        try:
            return self.fast(*args, **kwargs)
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            self._disable(error)
            if isinstance(self.module, torch.nn.Module) and _module_uses_xpu(self.module):
                try:
                    gpu_empty_cache("xpu")
                except Exception:
                    pass
            return self.module(*args, **kwargs)
