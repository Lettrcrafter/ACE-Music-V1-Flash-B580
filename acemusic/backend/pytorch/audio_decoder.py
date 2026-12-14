"""Decode audio latents to 48 kHz stereo with the native PyTorch spectral model."""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrize import remove_parametrizations

from ...host.accelerator import (
    gpu_current_stream,
    gpu_device_context,
    gpu_empty_cache,
    gpu_graph,
    gpu_graph_context,
    gpu_has_graph,
    gpu_stream,
    gpu_stream_context,
    gpu_synchronize,
    gpu_total_memory,
    is_gpu_type,
    is_xpu_type,
)
from ...host.logging_setup import get_logger
from . import compiled
from .compiled import Compiled
from .audio_decoder_model import SnakeBeta1d, SnakeBeta2d, SpecDecoder, istft_center_true
from .xpu_kernels import triton_snake_beta

log = get_logger("audio/decoder")

# Intel Arc B580 (12 GiB XPU under Windows WDDM) hits a sharp oneDNN ConvTranspose2d
# workspace paging cliff at 128-frame chunks under LM/DiT co-residency. Defaulting XPU
# cards with <= 13 GiB dedicated VRAM to 64-frame / 16-overlap chunks halves activation
# and workspace VRAM while preserving >100 dB waveform equivalence.
_XPU_ADAPTIVE_CHUNK_VRAM_LIMIT = 13 * 2**30
_XPU_DEFAULT_CHUNK_FRAMES = 64
_XPU_DEFAULT_CHUNK_OVERLAP = 16


def resolve_chunk_config(device, config: dict) -> tuple[int, int]:
    """Resolve ``(chunk_frames, chunk_overlap)`` from env overrides, device VRAM, and config."""
    base_chunk = int(config.get("chunk_frames", 128))
    base_overlap = int(config.get("chunk_overlap", 32))
    dev = torch.device(device)

    constrained_xpu = False
    if is_xpu_type(dev.type):
        try:
            constrained_xpu = gpu_total_memory(dev) <= _XPU_ADAPTIVE_CHUNK_VRAM_LIMIT
        except Exception:
            constrained_xpu = True

    chunk_env = os.environ.get("ACEMUSIC_DECODER_CHUNK", "").strip()
    overlap_env = os.environ.get("ACEMUSIC_DECODER_OVERLAP", "").strip()

    if chunk_env:
        chunk = int(chunk_env)
    elif constrained_xpu:
        chunk = min(base_chunk, _XPU_DEFAULT_CHUNK_FRAMES)
    else:
        chunk = base_chunk

    if overlap_env:
        overlap = int(overlap_env)
    elif chunk == base_chunk:
        overlap = base_overlap
    elif constrained_xpu and chunk == _XPU_DEFAULT_CHUNK_FRAMES and base_chunk == 128 and base_overlap == 32:
        overlap = _XPU_DEFAULT_CHUNK_OVERLAP
    else:
        scaled = min(base_overlap, int(round(base_overlap * (chunk / max(base_chunk, 1)))))
        if base_overlap > 0 and chunk >= 4:
            overlap = max(2, min(chunk - 2, (scaled // 2) * 2))
        else:
            overlap = max(0, min(chunk - 1, scaled))

    if chunk < 1:
        raise ValueError(f"ACEMUSIC_DECODER_CHUNK must be >= 1, got {chunk}")
    if overlap < 0 or overlap >= chunk:
        raise ValueError(
            f"ACEMUSIC_DECODER_OVERLAP must satisfy 0 <= overlap < chunk_frames, got overlap={overlap}, chunk={chunk}"
        )
    return chunk, overlap


class _FoldedSnake(nn.Module):
    """Apply the alpha and inverse-beta factors stored in the portable weight bundle."""

    def __init__(self, snake):
        super().__init__()
        self.register_buffer("alpha", torch.empty_like(snake.alpha))
        self.register_buffer("inverse_beta", torch.empty_like(snake.beta))
        self.shape = (1, -1, 1) if isinstance(snake, SnakeBeta1d) else (1, 1, 1, -1)

    def forward(self, x):
        if torch.compiler.is_compiling():
            alpha = self.alpha.view(self.shape)
            inverse_beta = self.inverse_beta.view(self.shape)
            s = torch.sin(x * alpha)
            return x + (s * s) * inverse_beta
        is_1d = len(self.shape) == 3
        if (
            x.device.type == "xpu"
            and os.environ.get("ACEMUSIC_XPU_KERNELS", "1") != "0"
            and (
                x.is_contiguous()
                or (not is_1d and x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last))
            )
        ):
            return triton_snake_beta(x, self.alpha, self.inverse_beta, is_1d=is_1d)
        alpha = self.alpha.view(self.shape)
        inverse_beta = self.inverse_beta.view(self.shape)
        # One in-place tensor instead of four elementwise results.
        y = x * alpha
        torch.sin(y, out=y)
        y.mul_(y).mul_(inverse_beta).add_(x)
        return y


def _load_folded(model, path):
    """Undo the bundle's convolution axis permutation without requantizing weights."""
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        state = {name: weights.get_tensor(name) for name in weights.keys()}
    for name, module in list(model.named_modules()):
        if isinstance(module, (SnakeBeta1d, SnakeBeta2d)):
            model.set_submodule(name, _FoldedSnake(module))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            remove_parametrizations(module, "weight", leave_parametrized=True)
            key = name + ".weight"
            value = state[key]
            if value.ndim == 2:
                value = value.reshape(module.weight.shape)
            elif isinstance(module, nn.ConvTranspose2d):
                value = value.permute(3, 0, 1, 2)
            else:
                value = value.permute(0, 3, 1, 2)
            state[key] = value.contiguous()
    model.load_state_dict(state, assign=True)


class AceMusicFlashAudioDecoder:
    """Native stereo decoder with the streaming player's chunk ownership convention.

    Pass the distributed decoder directory (config.json and weights.safetensors).
    """

    def __init__(self, assets: Path, device):
        assets = Path(assets)
        self.device = torch.device(device)
        config = json.loads((assets / "config.json").read_text())

        # Build shapes without allocating or initializing a second full decoder.
        with torch.device("meta"):
            self.model = SpecDecoder(C0=config["width"])
        _load_folded(self.model, assets / "weights.safetensors")
        self.window = torch.hann_window(config.get("fft_size", 4096)).to(self.device)
        self.model.requires_grad_(False).eval()
        # The network runs in float16 on CUDA (and Moore Threads' MUSA) by default: about
        # 2.5 times faster with half the weights and activations, 54 dB from the float32
        # output on a test window. ACEMUSIC_DECODER_HALF=0 keeps it in float32. The
        # inverse STFT stays float32.
        self.half = is_gpu_type(self.device.type) and os.environ.get("ACEMUSIC_DECODER_HALF", "1") == "1"
        self.channels_last = os.environ.get("ACEMUSIC_DECODER_NHWC", "0") == "1"
        # Convert before the upload: converting on the GPU holds the float32 weights there
        # too, which put an 8 GB card over the low-VRAM cap of 3.5 GiB while it loaded.
        if self.half:
            self.model.half()
        if self.channels_last:
            self.model.set_channels_last(True)
        self.model.to(self.device)
        self.chunk, self.overlap = resolve_chunk_config(self.device, config)
        # TorchInductor by default on CUDA, opt-in on XPU/MUSA via ACEMUSIC_COMPILE=1.
        # Every chunk but a short song's only one has chunk_frames frames, so the network is
        # compiled for that shape alone.
        use_compile = compiled.enabled(self.device, default=True)
        self.forward = Compiled(self.model, "audio decoder", dynamic=False) if use_compile else self.model
        self.samples_per_latent = config.get("samples_per_latent", 1920)
        self._graph = None
        self._graph_in = None
        self._graph_out = None
        use_graph = (
            is_gpu_type(self.device.type)
            and gpu_has_graph(self.device)
            and os.environ.get("ACEMUSIC_LOW_VRAM") != "1"
            and os.environ.get("ACEMUSIC_DECODER_GRAPH", "0") == "1"
            and not use_compile
        )
        if use_graph:
            self._capture_chunk_graph(config.get("latent_channels", 128))
        log.info(
            "audio decoder ready on {} (dtype={}, layout={}, chunk={}/{}, compile={})",
            self.device,
            "fp16" if self.half else "fp32",
            "nhwc" if self.channels_last else "nchw",
            self.chunk,
            self.overlap,
            "inductor" if use_compile else "off",
        )

    def _capture_chunk_graph(self, latent_channels: int):
        dtype = torch.float16 if self.half else torch.float32
        static_in = torch.zeros((1, latent_channels, self.chunk), dtype=dtype, device=self.device)
        try:
            with torch.inference_mode(), gpu_device_context(self.device):
                stream = gpu_stream(self.device)
                stream.wait_stream(gpu_current_stream(self.device))
                with gpu_stream_context(self.device, stream):
                    for _ in range(2):
                        self.model(static_in)
                gpu_current_stream(self.device).wait_stream(stream)
                gpu_synchronize(self.device)
                gpu_empty_cache(self.device)
                graph = gpu_graph(self.device)
                with gpu_graph_context(self.device, graph):
                    static_out = self.model(static_in)
                gpu_synchronize(self.device)
            self._graph = graph
            self._graph_in = static_in
            self._graph_out = static_out
            log.info("audio decoder captured {} for fixed {}-frame stereo chunks", type(graph).__name__, self.chunk)
        except Exception as error:
            log.warning("audio decoder graph capture failed ({}: {}); running eagerly", type(error).__name__, error)
            self._graph = None
            self._graph_in = None
            self._graph_out = None

    @torch.inference_mode()
    def _decode_chunk(self, latent):
        """Run the trained spectral head and the same centered inverse STFT as the reference."""
        features = latent.T.unsqueeze(0)
        inp = features.half() if self.half else features
        if len(latent) == self.chunk and self._graph is not None:
            self._graph_in.copy_(inp)
            self._graph.replay()
            left, right = self._graph_out
        else:
            network = self.forward if len(latent) == self.chunk else self.model
            left, right = network(inp)
        stereo = torch.cat((left, right), dim=0).float()
        spectrum = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)
        spectrum = F.pad(spectrum, (0, 0, 0, 1))  # the head omits the Nyquist bin
        waveforms = istft_center_true(spectrum, 4096, 480, 4096, self.window, len(latent) * self.samples_per_latent)
        return waveforms.T

    def iter_pcm(self, latent, *, start_sample=0):
        """Yield stable consecutive [samples, 2] tensors starting at a window-local offset."""
        latent = torch.as_tensor(latent, device=self.device, dtype=torch.float32)
        total = len(latent)
        spl = self.samples_per_latent
        if not 0 <= start_sample <= total * spl:
            raise ValueError("start_sample outside latent window")
        if start_sample == total * spl:
            return
        last = max(0, total - self.chunk)
        starts = list(range(0, last, self.chunk - self.overlap)) + [last]
        position = start_sample
        try:
            for start in starts:
                end = min(total, start + self.chunk)
                stable_end = end if start == last else end - self.overlap // 2
                if stable_end * spl <= position:
                    continue
                # Once published, earlier samples remain owned by their original chunk,
                # including when the last chunk is aligned to the end of a short tail.
                audio = self._decode_chunk(latent[start:end])
                yield audio[position - start * spl : (stable_end - start) * spl]
                position = stable_end * spl
        finally:
            if is_xpu_type(self.device.type):
                gpu_empty_cache(self.device)

    def decode(self, latent, *, start_sample=0):
        """Render the requested suffix as one contiguous [samples, 2] tensor."""
        pieces = list(self.iter_pcm(latent, start_sample=start_sample))
        return torch.cat(pieces) if pieces else self.window.new_empty((0, 2))
