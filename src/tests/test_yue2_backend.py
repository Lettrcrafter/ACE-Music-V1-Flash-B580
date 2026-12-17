"""Check YuE2's native backend selection without loading weights or requiring a GPU."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from acemusic.backend.yue2 import native


class Yue2BackendTests(unittest.TestCase):
    def pipeline(self, device, *, cuda, flash):
        # A build can register the ATen operator even when its CUDA kernel is absent.
        torch = Mock()
        torch.cuda.is_available.return_value = cuda
        torch.backends.cuda.is_flash_attention_available.return_value = flash
        pipeline = Mock()
        modules = {
            "torch": torch,
            "yue2.pipeline": SimpleNamespace(YuE2Pipeline=pipeline),
            "yue2.protocol": SimpleNamespace(GenerationConfig=Mock()),
        }
        args = SimpleNamespace(models=Path("models"), audio_device=device)
        with patch.dict(sys.modules, modules), patch.object(native, "load_yue2"):
            native.NativePipeline(args)
        kwargs = pipeline.call_args.kwargs
        self.assertEqual(kwargs["device"], device or "auto")
        return kwargs.get("backend", "torch")

    def test_cuda_without_flash_attention_uses_eager_on_the_same_device(self):
        for device in (None, "auto", "cuda", "cuda:1"):
            with self.subTest(device=device):
                self.assertEqual(self.pipeline(device, cuda=True, flash=False), "torch-eager")

    def test_keep_default_backend_on_supported_cuda_and_non_cuda(self):
        for device, cuda, flash in (
            (None, True, True),
            ("cuda:1", True, True),
            (None, False, False),
            ("cpu", True, False),
            ("mps", False, False),
        ):
            with self.subTest(device=device):
                self.assertEqual(self.pipeline(device, cuda=cuda, flash=flash), "torch")
