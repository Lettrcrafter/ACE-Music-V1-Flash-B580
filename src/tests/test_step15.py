"""Check ACE-Step's LM/audio boundary without loading weights or starting vLLM."""

import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from acemusic.backend import step15
from acemusic.backend.step15 import weights as step15_weights


class Step15CodesTest(unittest.TestCase):
    def test_length_is_planned_before_the_5hz_codes(self):
        from acemusic.backend.step15.lm import plan_duration

        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "song"
        tokenizer.encode.side_effect = lambda text, **_: list(map(ord, text))
        model = Mock()
        meta = dict(caption="Jazz", language="en", duration=None)
        for answer, cap, expected in [("86", None, 86), ("152", None, 152), ("182", 115, 115)]:
            model.sample.return_value = list(map(ord, answer))
            actual = plan_duration(tokenizer, model, "mlx", meta, "My lyrics", cap, lambda: False)
            self.assertEqual(actual, expected)
            prompt = "".join(map(chr, model.sample.call_args.args[0]))
            self.assertTrue(prompt.endswith("caption: Jazz\nduration: "))
        with self.assertRaises(InterruptedError):
            plan_duration(tokenizer, model, "mlx", meta, "My lyrics", None, lambda: True)

    def test_community_vae_requires_an_explicit_selection_and_complete_weights(self):
        from acemusic.backend.step15.audio import vae_path

        with TemporaryDirectory() as path:
            root = Path(path)
            (root / "vae").mkdir()
            self.assertEqual(vae_path(root), root / "vae")
            folder = root / "scragvae"
            folder.mkdir()
            (folder / "config.json").write_bytes(b" " * 425)
            with (folder / "diffusion_pytorch_model.safetensors").open("wb") as model:
                model.truncate(100)
                self.assertEqual(vae_path(root), root / "vae")
                with self.assertRaises(FileNotFoundError):
                    vae_path(root, "scragvae")
                model.truncate(674_821_856)
                self.assertEqual(vae_path(root), root / "vae")
                self.assertEqual(vae_path(root, "scragvae"), folder)

    def test_music_metadata_is_optional_and_preserved(self):
        args = SimpleNamespace(
            caption="Piano", seconds=12, language="unknown", bpm=None, keyscale=None, timesignature=None
        )
        metadata = {"caption": "Piano", "duration": 12, "language": "unknown"}
        self.assertEqual(step15.conditioning(args), metadata)
        args.bpm, args.keyscale, args.timesignature = 120, "C major", 4
        self.assertEqual(step15.conditioning(args), dict(metadata, bpm=120, keyscale="C major", timesignature=4))

    def test_peak_normalization_does_not_mask_silence_or_dc(self):
        tone = np.sin(np.arange(step15.SAMPLE_RATE) * 0.1)
        stereo = np.column_stack((tone, -tone))
        step15.check_pcm(stereo, 1)
        biased = stereo * 0.002 + np.array([0.8, -0.8])
        for invalid in (biased, stereo * 0, stereo * np.nan, stereo[:-1], stereo[:, :1]):
            with self.assertRaises(ValueError):
                step15.check_pcm(invalid, 1)

    def test_codebook_is_smaller_than_the_lm_audio_vocabulary(self):
        vocab = {f"<|audio_code_{i}|>": 151669 + i for i in range(65535)}
        tokenizer = Mock()
        tokenizer.get_vocab.return_value = vocab
        allowed = step15.audio_ids(tokenizer)
        self.assertEqual(allowed, range(151669, 215669))
        scores = step15.AudioOnly(allowed)(None, np.zeros((1, 217204)))
        self.assertEqual(np.flatnonzero(np.isfinite(scores[0])).tolist(), list(allowed))
        vocab["<|audio_code_42|>"] = 0
        with self.assertRaisesRegex(ValueError, "contiguous"):
            step15.audio_ids(tokenizer)

    def test_vllm_gets_a_single_prompt_and_a_bounded_audio_vocabulary(self):
        engine = Mock()
        engine.generate.return_value = [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[3, 4])])]
        vllm = SimpleNamespace(LLM=Mock(return_value=engine), SamplingParams=Mock())
        args = SimpleNamespace(lm=Path("local"), seed=1, backend="vllm")
        with patch.dict(sys.modules, vllm=vllm), patch.dict(os.environ):
            ids = step15.sample(args, [11, 22], range(3, 7), 2)
        self.assertEqual(ids, [3, 4])
        engine.generate.assert_called_once_with(
            [{"prompt_token_ids": [11, 22]}], vllm.SamplingParams.return_value, use_tqdm=False
        )
        params = vllm.SamplingParams.call_args.kwargs
        self.assertNotIn("allowed_token_ids", params)
        self.assertEqual(params["extra_args"], {"ace_audio_range": [3, 7]})
        self.assertEqual(vllm.LLM.call_args.kwargs["max_num_seqs"], 1)
        self.assertEqual(
            vllm.LLM.call_args.kwargs["logits_processors"], ["acemusic.backend.step15.vocab:AudioCodebook"]
        )
        self.assertEqual(params["max_tokens"], 2)
        self.assertFalse(params["detokenize"])
        self.assertNotIn("cfg_scale", params)

    def test_vllm_codebook_excludes_padding_and_resets_before_duration(self):
        interface = "vllm.v1.worker.gpu.sample.logits_processor.interface"
        with patch.dict(sys.modules, {interface: SimpleNamespace(LogitsProcessor=object)}):
            from acemusic.backend.step15.vocab import AudioCodebook

            processor = AudioCodebook()
            scores = np.zeros((1, 217204))
            request = SimpleNamespace(extra_args={"ace_audio_range": [151669, 215669]})
            self.assertTrue(processor.add_request(0, request))
            actual = processor.apply(scores.copy(), None)
            expected = step15.AudioOnly(range(151669, 215669))(None, scores.copy())
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(np.isfinite(actual).sum(), 64000)
            self.assertFalse(processor.add_request(0, SimpleNamespace(extra_args=None)))
            self.assertTrue(np.isfinite(processor.apply(scores, None)).all())

    def test_formats_are_not_interchangeable_even_when_ids_fit(self):
        data = dict(format=step15.FORMAT, metadata={"duration": 12}, codes=[0, 63999] * 30)
        step15.validate(data)
        for invalid in [
            dict(format="yue2-native-25hz-v1"),
            dict(codes=[0] * 300),
            dict(codes=[1] * 59),
            *(dict(codes=[value] * 60) for value in [-1, 64000, True, 1.0]),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                step15.validate({**data, **invalid})


class Step15WeightsTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.fsq = dict(fsq_input_levels=[8, 8, 8, 5, 5, 5], pool_window_size=5)

    def write(self, name, data):
        file = self.root / name
        file.parent.mkdir(exist_ok=True)
        file.write_text(json.dumps(data))

    def test_use_turbo_flag_instead_of_model_name(self):
        for turbo, steps, cfg in [(False, 50, 7), (True, 8, 1)]:
            self.write("config.json", dict(self.fsq, model_type="acestep", is_turbo=turbo))
            params = step15.recipe(self.root)
            self.assertEqual(params["num_inference_steps"], steps)
            self.assertEqual(params["guidance_scale"], cfg)

    def test_initial_recipe_is_4b_lm_with_4b_sft(self):
        release = step15.DIT_RELEASES[step15.DEFAULT_DIT]
        self.assertEqual(step15.DEFAULT_LM_SIZE, "4B")
        self.assertEqual((release["dit_size"], release["variant"]), ("4B", "sft"))

    def test_both_sizes_have_separate_turbo_and_sft_weights(self):
        variants = {"turbo", "sft", "xl-turbo", "xl-sft"}
        self.assertEqual(set(step15.DIT_RELEASES), variants)
        for key in variants:
            with self.subTest(key=key):
                item = step15.DIT_RELEASES[key]
                self.assertEqual(item["model"], "ace-step-1.5")
                self.assertEqual(item["dit_size"], "4B" if key.startswith("xl-") else "2B")
                turbo = key.endswith("turbo")
                self.assertEqual(item["variant"], "turbo" if turbo else "sft")
                config = dict(self.fsq, model_type="acestep", model_version="base", is_turbo=turbo)
                self.write("config.json", config)
                # Small fixtures keep this independent of the real model files.
                weights = key.encode()
                (self.root / "model.safetensors").write_bytes(weights)
                digest = hashlib.sha256(weights).hexdigest()
                with patch.dict(item["original"], sha256={"model.safetensors": digest}):
                    self.assertEqual(step15.recipe(self.root, key), step15.sampling_params(turbo))
                    self.write("config.json", dict(config, is_turbo=not turbo))
                    with self.assertRaisesRegex(ValueError, "incompatible"):
                        step15.recipe(self.root, key)

    def test_base_cannot_be_selected_as_sft(self):
        self.write("config.json", dict(self.fsq, model_type="acestep", is_turbo=False))
        (self.root / "model.safetensors").write_bytes(b"base")
        with self.assertRaisesRegex(ValueError, "do not match sft"):
            step15.recipe(self.root, "sft")
        with self.assertRaisesRegex(ValueError, "Unexpected DiT weight files"):
            step15.recipe(self.root, "xl-sft")

    def test_unknown_turbo_flag_never_enables_guidance(self):
        for flag in (None, 0, "false", "true"):
            self.write("config.json", dict(self.fsq, model_type="acestep", is_turbo=flag))
            with self.assertRaisesRegex(ValueError, "boolean is_turbo"):
                step15.recipe(self.root)

    def test_diffusers_requires_a_real_code_path(self):
        index = dict(_class_name="AceStepPipeline", audio_tokenizer=["ace_step", "AceStepAudioTokenizer"])
        self.write("model_index.json", index)
        with self.assertRaisesRegex(ValueError, "detokenizer"):
            step15.recipe(self.root)
        self.write(
            "model_index.json", dict(index, audio_token_detokenizer=["ace_step", "AceStepAudioTokenDetokenizer"])
        )
        self.write("transformer/config.json", dict(is_turbo=False))
        self.write("audio_tokenizer/config.json", self.fsq)
        self.assertEqual(step15.recipe(self.root)["guidance_scale"], 7)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            step15.recipe(self.root, "xl-turbo")
        with self.assertRaisesRegex(ValueError, "No verified"):
            step15.recipe(self.root, "sft")
        with self.assertRaisesRegex(ValueError, "Unexpected DiT"):
            step15.recipe(self.root, "xl-sft")
        self.write("audio_tokenizer/config.json", dict(self.fsq, pool_window_size=4))
        with self.assertRaisesRegex(ValueError, "codebook"):
            step15.recipe(self.root)

    def test_original_checkpoint_mapping_and_shards(self):
        self.assertEqual(step15_weights.parameter("null_condition_emb"), ("encoder", "null_condition_emb"))
        self.assertEqual(step15_weights.parameter("decoder.proj_out.1.weight"), ("decoder", "proj_out_conv.weight"))
        self.assertEqual(step15_weights.parameter("encoder.a.o_proj.weight"), ("encoder", "a.to_out.0.weight"))
        self.assertEqual(step15_weights.shards(self.root), [self.root / "model.safetensors"])
        index = "model.safetensors.index.json"
        self.write(index, {"weight_map": {"a": "1.safetensors", "b": "1.safetensors"}})
        self.assertEqual(step15_weights.shards(self.root), [self.root / "1.safetensors"])
        self.write(index, {"weight_map": {"a": "../other.safetensors"}})
        with self.assertRaisesRegex(ValueError, "shard"):
            step15_weights.shards(self.root)
