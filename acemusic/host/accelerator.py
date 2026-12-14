"""Let Moore Threads GPUs (MUSA) follow this project's CUDA code path.

PyTorch's MUSA build registers the ``musa`` device only when ``torch_musa`` is imported,
and ``torchada`` then redirects ``torch.cuda`` and ``torch.device("cuda")`` onto that
device. Both imports must happen before the first ``import torch`` in the process: once
torch is loaded, the CUDA module cannot be redirected any more. A plain PyTorch worker
therefore calls :func:`enable_gpu_compatibility` at the top of its own module, before any
module that imports torch.

The vLLM worker does not: vLLM's MUSA build activates the device through its own platform
plugin, and it is the authority on ``torch.cuda`` in that process.

On a machine without ``torch_musa`` both imports are skipped and nothing changes: the
ordinary CUDA, ROCm, MPS and CPU paths keep their behavior. On a machine with the package
but no usable MUSA device, the layer is not loaded either, and the worker falls back to
the CPU as it does without a CUDA GPU.

``torchada`` deliberately leaves ``torch.cuda.is_available()`` reporting False on MUSA so
downstream code can detect the platform. This is a CUDA-only code base, so the bootstrap
sets ``TORCHADA_FORCE_CUDA_AVAILABLE=1`` (its documented switch for CUDA-only projects)
and the existing ``torch.cuda`` checks, device selection and memory budgets run unchanged.
"""

from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import sys


#: ``torch.device.type`` values that name a GPU this project renders on: PyTorch's CUDA
#: spelling (which also covers ROCm), Moore Threads' MUSA spelling, and Intel Arc XPU.
GPU_DEVICE_TYPES = ("cuda", "musa", "xpu")


def is_gpu_type(kind: str) -> bool:
    """Whether a ``torch.device.type`` string names a GPU this project runs on.

    ``torchada`` normalizes ``torch.device("cuda")`` to type ``"musa"`` on a MUSA build,
    and Intel Arc GPUs use PyTorch's native ``"xpu"`` backend, so code that branches on
    ``"cuda"`` must ask this instead. The helper imports nothing from torch and is safe to
    call before the framework is loaded.
    """
    return kind in GPU_DEVICE_TYPES


def is_xpu_type(kind: str) -> bool:
    """Whether a device type string names an Intel XPU (Arc / Battlemage) device."""
    return kind == "xpu"


def ensure_xpu_triton_env() -> None:
    """Configure persistent SPIR-V cache and userspace MSVC toolchain for Triton-XPU on Windows."""
    if os.name != "nt":
        return
    repo_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("TRITON_CACHE_DIR", str(repo_root / ".triton-cache"))
    if shutil.which("cl.exe") is not None:
        return
    # Check userspace MSVC toolchain (e.g. G:\Local Inference\bin\msvc) if present.
    candidates = []
    if custom := os.environ.get("ACEMUSIC_MSVC_ROOT"):
        candidates.append(Path(custom))
    candidates.append(Path(r"G:\Local Inference\bin\msvc"))
    for root in candidates:
        vc_base = root / "VC" / "Tools" / "MSVC"
        kits_base = root / "Windows Kits" / "10"
        if not vc_base.is_dir() or not kits_base.is_dir():
            continue
        vc_versions = sorted((p for p in vc_base.iterdir() if p.is_dir()), reverse=True)
        sdk_versions = (
            sorted((p for p in (kits_base / "Include").iterdir() if p.is_dir()), reverse=True)
            if (kits_base / "Include").is_dir()
            else []
        )
        if not vc_versions or not sdk_versions:
            continue
        vc = vc_versions[0]
        sdk_ver = sdk_versions[0].name
        bins = [
            vc / "bin" / "Hostx64" / "x64",
            kits_base / "bin" / sdk_ver / "x64",
            kits_base / "bin" / sdk_ver / "x64" / "ucrt",
        ]
        includes = [
            vc / "include",
            kits_base / "Include" / sdk_ver / "ucrt",
            kits_base / "Include" / sdk_ver / "shared",
            kits_base / "Include" / sdk_ver / "um",
            kits_base / "Include" / sdk_ver / "winrt",
            kits_base / "Include" / sdk_ver / "cppwinrt",
        ]
        libs = [
            vc / "lib" / "x64",
            kits_base / "Lib" / sdk_ver / "ucrt" / "x64",
            kits_base / "Lib" / sdk_ver / "um" / "x64",
        ]
        existing_bins = [str(p) for p in bins if p.is_dir()]
        if existing_bins:
            os.environ["PATH"] = os.pathsep.join([*existing_bins, os.environ.get("PATH", "")])
        existing_inc = [str(p) for p in includes if p.is_dir()]
        if existing_inc:
            prev = os.environ.get("INCLUDE", "")
            os.environ["INCLUDE"] = os.pathsep.join([*existing_inc, *([prev] if prev else [])])
        existing_lib = [str(p) for p in libs if p.is_dir()]
        if existing_lib:
            prev = os.environ.get("LIB", "")
            os.environ["LIB"] = os.pathsep.join([*existing_lib, *([prev] if prev else [])])
        os.environ.setdefault("VSCMD_ARG_HOST_ARCH", "x64")
        os.environ.setdefault("VSCMD_ARG_TGT_ARCH", "x64")
        os.environ.setdefault("VCToolsVersion", vc.name)
        os.environ.setdefault("VCToolsInstallDir", str(vc) + os.sep)
        os.environ.setdefault("WindowsSDKVersion", sdk_ver + os.sep)
        os.environ.setdefault("WindowsSdkBinPath", str(kits_base / "bin") + os.sep)
        break


def _device_type(device) -> str:
    if device is None:
        return ""
    if isinstance(device, str):
        return device.split(":", 1)[0]
    return getattr(device, "type", "")


def gpu_available() -> bool:
    """Whether CUDA/ROCm/MUSA or Intel XPU is available in this PyTorch environment."""
    import torch

    if torch.cuda.is_available():
        return True
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def default_gpu_device() -> str:
    """Best available PyTorch device string: cuda, xpu, mps, or cpu."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        ensure_xpu_triton_env()
        return "xpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def gpu_synchronize(device=None) -> None:
    """Synchronize the given GPU device (CUDA/ROCm/MUSA, Intel XPU, or Apple MPS)."""
    import torch

    kind = _device_type(device)
    if kind == "xpu" or (not kind and hasattr(torch, "xpu") and torch.xpu.is_available() and not torch.cuda.is_available()):
        torch.xpu.synchronize(device) if device is not None else torch.xpu.synchronize()
    elif kind in ("cuda", "musa") or (not kind and torch.cuda.is_available()):
        torch.cuda.synchronize(device) if device is not None else torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def gpu_empty_cache(device=None) -> None:
    """Release cached allocator blocks on CUDA/ROCm/MUSA or Intel XPU."""
    import torch

    kind = _device_type(device)
    if kind == "xpu" or (not kind and hasattr(torch, "xpu") and torch.xpu.is_available() and not torch.cuda.is_available()):
        torch.xpu.empty_cache()
    elif kind in ("cuda", "musa") or (not kind and torch.cuda.is_available()):
        torch.cuda.empty_cache()


def gpu_device_name(device=None) -> str:
    """Human-readable name of the CUDA/ROCm/MUSA or Intel XPU device."""
    import torch

    kind = _device_type(device)
    if kind == "xpu":
        return torch.xpu.get_device_name(device)
    if kind in ("cuda", "musa"):
        return torch.cuda.get_device_name(device)
    return str(device)


def gpu_total_memory(device=None) -> int:
    """Total dedicated memory in bytes for CUDA/ROCm/MUSA or Intel XPU."""
    import torch

    kind = _device_type(device)
    if kind == "xpu":
        return int(torch.xpu.get_device_properties(device).total_memory)
    return int(torch.cuda.get_device_properties(device).total_memory)


def gpu_memory_allocated(device=None) -> int:
    """Currently allocated device memory in bytes."""
    import torch

    kind = _device_type(device)
    if kind == "xpu":
        return int(torch.xpu.memory_allocated(device))
    if kind in ("cuda", "musa"):
        return int(torch.cuda.memory_allocated(device))
    return 0


def gpu_max_memory_allocated(device=None) -> int:
    """Peak allocated device memory in bytes."""
    import torch

    kind = _device_type(device)
    if kind == "xpu":
        return int(torch.xpu.max_memory_allocated(device))
    if kind in ("cuda", "musa"):
        return int(torch.cuda.max_memory_allocated(device))
    return 0


def gpu_set_memory_fraction(fraction: float, device=None) -> bool:
    """Cap the caching allocator fraction when supported by the backend."""
    import torch

    kind = _device_type(device)
    index = getattr(device, "index", None) or 0
    if kind == "xpu":
        setter = getattr(torch.xpu, "set_per_process_memory_fraction", None)
        if setter is None:
            return False
        try:
            setter(fraction, index)
            return True
        except Exception:
            return False
    if kind in ("cuda", "musa"):
        torch.cuda.set_per_process_memory_fraction(fraction, index)
        return True
    return False


def gpu_has_graph(device) -> bool:
    """Whether native hardware graph capture (CUDAGraph / XPUGraph) is available."""
    import torch

    kind = _device_type(device)
    if kind == "xpu":
        return hasattr(torch.xpu, "XPUGraph")
    return kind in ("cuda", "musa") and hasattr(torch.cuda, "CUDAGraph")


def gpu_stream(device):
    """Create a new private stream on CUDA/ROCm/MUSA or Intel XPU."""
    import torch

    if _device_type(device) == "xpu":
        return torch.xpu.Stream(device=device)
    return torch.cuda.Stream(device=device)


def gpu_current_stream(device):
    """Return the active stream for CUDA/ROCm/MUSA or Intel XPU."""
    import torch

    if _device_type(device) == "xpu":
        return torch.xpu.current_stream(device)
    return torch.cuda.current_stream(device)


def gpu_stream_context(device, stream):
    """Context manager setting the active stream."""
    import torch

    if _device_type(device) == "xpu":
        return torch.xpu.stream(stream)
    return torch.cuda.stream(stream)


def gpu_device_context(device):
    """Context manager selecting the active GPU device."""
    import torch

    if _device_type(device) == "xpu":
        return torch.xpu.device(device)
    return torch.cuda.device(device)


def gpu_graph(device):
    """Instantiate a native CUDAGraph or Intel XPUGraph object."""
    import torch

    if _device_type(device) == "xpu":
        return torch.xpu.XPUGraph()
    return torch.cuda.CUDAGraph()


def gpu_graph_context(device, graph, stream=None):
    """Context manager for capturing a CUDA or Intel XPU hardware graph."""
    import torch

    if _device_type(device) == "xpu":
        return torch.xpu.graph(graph, stream=stream) if stream is not None else torch.xpu.graph(graph)
    return torch.cuda.graph(graph, stream=stream) if stream is not None else torch.cuda.graph(graph)


def gpu_api(kind: str):
    """The ``torch`` module that drives a GPU of this ``torch.device.type``.

    Intel GPUs (``"xpu"``) have their own ``torch.xpu``. The types in :data:`GPU_DEVICE_TYPES`
    go through ``torch.cuda``, which ``torchada`` redirects to the device on MUSA.
    """
    import torch

    return torch.xpu if kind == "xpu" else torch.cuda


def enable_gpu_compatibility() -> bool:
    """Load the MUSA compatibility layer when it is installed, before ``import torch``.

    Returns whether the layer was loaded. Call it at the top of an inference entry point,
    before any module that imports torch. Calling it again is harmless, and when torch is
    already loaded it does nothing (the CUDA module can no longer be redirected).
    """
    if "torch" in sys.modules:
        # Too late to redirect torch.cuda; importing the layer now would only half-apply it.
        return False
    if _find_spec("torch_musa") is None:
        # Not a Moore Threads machine: leave every other device path untouched.
        return False
    try:
        import torch_musa  # noqa: F401  (registers torch.musa before torch is imported)
    except Exception:
        # Installed but unusable here (no driver, wrong build): keep the CPU/CUDA path.
        return False
    import torch

    if not torch.musa.is_available():
        # A MUSA build without a usable device; do not redirect torch.cuda to it.
        return False
    if _find_spec("torchada") is None:
        return False
    # This code base uses torch.cuda.* throughout, so ask TorchAda to answer as it does on
    # CUDA. Set before the import because TorchAda reads the switch while patching.
    os.environ.setdefault("TORCHADA_FORCE_CUDA_AVAILABLE", "1")
    try:
        import torchada  # noqa: F401  (redirects torch.cuda and torch.device before use)
    except Exception:
        return False
    allow_transformers_musa_kernels()
    return True


#: Kernel packages whose MUSA support this project relies on. Transformers only calls an
#: installed package on a device it lists for that package, so a Moore Threads card needs
#: ``musa`` added; the packages themselves work there (causal_conv1d builds for MUSA, and
#: flash-linear-attention's Triton kernels compile for it).
MUSA_KERNEL_PACKAGES = ("causal_conv1d", "fla")


def allow_transformers_musa_kernels() -> bool:
    """Let Transformers dispatch its Qwen3.5 GDN kernels to MUSA inputs.

    ``transformers/integrations/hub_kernels.py`` wraps ``causal_conv1d_fn`` and
    ``chunk_gated_delta_rule`` and falls back to a reference PyTorch path whenever the
    inputs' ``device.type`` is absent from ``_PACKAGE_SUPPORTED_DEVICES`` (which lists only
    ``cuda`` and a few other accelerators). The wrapper reads that list once, when the
    model module is imported, so this must run before ``transformers.models.qwen3_5``.
    Without torch_musa nothing changes; a different Transformers layout is skipped.
    """
    if "musa" not in GPU_DEVICE_TYPES:  # pragma: no cover - kept next to GPU_DEVICE_TYPES
        return False
    try:
        from transformers.integrations import hub_kernels
    except Exception:
        # Transformers is not installed, or has no such module: nothing to enable.
        return False
    supported = getattr(hub_kernels, "_PACKAGE_SUPPORTED_DEVICES", None)
    if not isinstance(supported, dict):
        return False
    changed = False
    for package in MUSA_KERNEL_PACKAGES:
        devices = supported.get(package)
        if isinstance(devices, tuple) and "musa" not in devices:
            supported[package] = (*devices, "musa")
            changed = True
    return changed


def _find_spec(name: str):
    """``find_spec`` that treats a broken package as absent instead of raising."""
    try:
        return find_spec(name)
    except (ImportError, ValueError):
        return None
