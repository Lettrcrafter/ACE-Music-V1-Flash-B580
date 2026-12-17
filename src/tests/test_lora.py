"""Adapter contract and numerical tests. All fixtures are tiny local tensors."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from acemusic import lora
from acemusic.backend.cpp.lora import translate

TORCH = importlib.util.find_spec("torch") is not None


class AdapterTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(lora.ENV, None)
        self.a = np.array([[1, 2, 3], [3, 4, 5]], dtype="float32")
        self.b = np.array([[0, 1], [1, 0], [1, 1], [1, -1]], dtype="float32")

    def write(self, key, filename="style.safetensors", **metadata):
        path = self.root / filename
        save_file({key.format("A"): self.a, key.format("B"): self.b}, str(path), metadata=metadata)
        return path

    def test_folder_and_peft_file_share_identity_and_use_alpha(self):
        path = self.write("base_model.model.layers.0.self_attn.q_proj.lora_{}.weight", "adapter_model.safetensors")
        config = self.root / "adapter_config.json"
        config.write_text(json.dumps(dict(lora_alpha=8, r=2, base_model_name_or_path="acestep-v15-xl-sft")))
        info = lora.configure(self.root, 0.5, "ace-step-1.5", "xl-sft")
        self.assertEqual(info, lora.configure(path, 0.5, "ace-step-1.5", "xl-sft"))
        self.assertEqual(set(info), {"name", "scale", "sha256"})
        self.assertEqual(info["name"], self.root.name)
        pair = lora.read("ace-step-1.5", "np")["decoder.layers.0.self_attn.q_proj.weight"]
        self.assertEqual(pair.factor, 2)
        with self.assertRaisesRegex(ValueError, "xl-sft"):
            lora.configure(path, 1, "ace-step-1.5", "turbo")
        lora.configure(path, 1, "ace-step-1.5", "xl-sft")
        config.write_text('{"lora_alpha": 4}')
        with self.assertRaisesRegex(ValueError, "changed"):
            lora.read("ace-step-1.5", "np")

    def test_yue2_ar_and_nar(self):
        for block in ("self_attn", "nar_self_attn"):
            path = self.write("layers.3." + block + ".q_proj.lora_{}", lora_scale="0.3", base_model="m-a-p/YuE2-3B")
            lora.configure(path, 0.5, "yue2")
            key = "model.layers.3." + block + ".q_proj.weight"
            self.assertAlmostEqual(lora.read("yue2", "np")[key].factor, 0.15)
            with self.assertRaisesRegex(ValueError, "requires yue2"):
                lora.configure(path, 1, "flash")

    def test_legacy_step_and_unload(self):
        path = self.write("transformer.transformer_blocks.4.attn.to_out.0.lora_{}.weight", lora.FILES[1])
        lora.configure(path, 1, "ace-step-1.0")
        pair = lora.read("ace-step-1.0", "np")["transformer_blocks.4.attn.to_out.0.weight"]
        with self.assertRaisesRegex(ValueError, "needs"):
            pair.check("test", (3, 4))
        self.assertIsNone(lora.configure(None, 1, "flash"))
        self.assertEqual(lora.read("flash", "np"), {})

    def test_partial_ambiguous_and_invalid(self):
        path = self.root / "a.safetensors"
        save_file({"1/mlp.up_proj/A": self.a}, str(path))
        lora.configure(path, 1, "flash")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            lora.read("flash", "np")
        self.write("0/linear_attn.in_proj_a/{}")
        with self.assertRaisesRegex(ValueError, "single"):
            lora.resolve(self.root)
        for scale in (-1, 0, float("nan"), 3):
            with self.assertRaises(ValueError):
                lora.configure(path, scale, "flash")

    def test_reject_corrupt_weights(self):
        self.a[0, 0] = np.nan
        path = self.write("0/mlp.up_proj/{}")
        lora.configure(path, 1, "flash")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            lora.read("flash", "np")
        self.a = np.zeros_like(self.a, dtype=np.int32)
        with self.assertRaisesRegex(ValueError, "floating-point"):
            lora.configure(self.write("0/mlp.up_proj/{}"), 1, "flash")

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "optional MLX runtime")
    def test_mlx_dense_and_prequantized(self):
        import mlx.core as mx
        import mlx.nn as nn

        from acemusic.backend.mlx.lora import AdaptedLinear, _merge

        # Match Flash's rank-8 projection and use whole quantization groups.
        rng = np.random.default_rng(7)
        # Exact binary fractions keep the reference stable across Metal matmul modes.
        a = rng.integers(-8, 9, (8, 512)).astype("float32") / 64
        b = rng.integers(-8, 9, (64, 8)).astype("float32") / 64
        pair = lora.Pair(mx.array(a), mx.array(b), 0.5)
        original = mx.ones((64, 512))
        expected = 0.5 * (b @ a)
        np.testing.assert_allclose(np.array(_merge("test", original, pair)), 1 + expected, atol=1e-6)
        base = nn.QuantizedLinear(512, 64, bias=False, group_size=64, bits=4)
        x = mx.ones((1, 512))
        actual = AdaptedLinear(base, pair)(x) - base(x)
        np.testing.assert_allclose(np.array(actual), expected.sum(1)[None, :], atol=2e-4)

    def test_gguf_coda_and_shared_core(self):
        for physical, logical in ((8, 8), (16, 32)):
            path = self.write(str(physical) + "/mlp.down_proj/{}", alpha="6")
            lora.configure(path, 0.5, "flash")
            target = f"blk.{logical}.ffn_down.weight"
            ((name, a, b),) = translate(lora.read("flash", "np"), {target: (4, 3)})
            self.assertEqual(name, target)
            np.testing.assert_allclose(b @ a, 1.5 * (self.b @ self.a))

    @unittest.skipUnless(TORCH, "optional torch runtime")
    def test_torch_result_and_original_storage(self):
        import torch

        path = self.write("8/mlp.down_proj/{}", alpha="8")
        lora.configure(path, 0.125, "flash")
        name = "model.language_model.layers.8.mlp.down_proj.weight"
        original = torch.ones(4, 3)
        changed = dict(lora.flash_weights([(name, original)]))[name]
        np.testing.assert_allclose(changed.numpy(), 1 + 0.5 * (self.b @ self.a))
        self.assertTrue(torch.all(original == 1))
        with self.assertRaises(ValueError):
            list(lora.flash_weights([]))

    @unittest.skipUnless(TORCH and importlib.util.find_spec("compressed_tensors"), "optional packed runtime")
    def test_group_quantization(self):
        import torch
        from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32, unpack_from_int32

        from acemusic.backend.pytorch.lora import merge_packed

        a = torch.tensor(self.a).repeat(1, 8)
        b = torch.tensor(self.b).repeat(2, 1)
        pair = lora.Pair(a, b, 0.25)
        codes = torch.ones(8, 24, dtype=torch.int8)
        for bits in (4, 8):
            for asymmetric in (True, False):
                group = dict(weight_packed=pack_to_int32(codes, bits), weight_scale=torch.full((8, 3), 0.1))
                if asymmetric:
                    group["weight_zero_point"] = pack_to_int32(torch.zeros(8, 3, dtype=torch.int8), bits, packed_dim=0)
                merge_packed("test", group, pair)
                scale = group["weight_scale"]
                decoded = unpack_from_int32(group["weight_packed"], bits, codes.shape).float().view(8, 3, 8)
                if asymmetric:
                    zero = unpack_from_int32(group["weight_zero_point"], bits, scale.shape, packed_dim=0)
                    decoded -= zero.unsqueeze(-1)
                error = (decoded * scale.unsqueeze(-1)).reshape_as(codes) - (0.1 + 0.25 * (b @ a))
                self.assertTrue((error.abs().view(8, 3, 8) <= 0.501 * scale.unsqueeze(-1)).all())

    @unittest.skipUnless(TORCH, "optional torch runtime")
    def test_packed_int8_preserves_representation(self):
        import torch

        from acemusic.backend.pytorch.lora import merge_packed

        pair = lora.Pair(torch.tensor(self.a), torch.tensor(self.b), 0.25)
        group = dict(weight=torch.ones(4, 3, dtype=torch.int8), weight_scale=torch.full((4, 1), 0.1))
        merge_packed("layer", group, pair)
        self.assertEqual(group["weight"].dtype, torch.int8)
        decoded = group["weight"].float() * group["weight_scale"]
        np.testing.assert_allclose(decoded.numpy(), 0.1 + 0.25 * (self.b @ self.a), atol=0.012)


if __name__ == "__main__":
    unittest.main()
