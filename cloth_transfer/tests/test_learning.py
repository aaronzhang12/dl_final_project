import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cloth_transfer.data.splits import make_splits, validate_splits

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


class SplitTests(unittest.TestCase):
    def test_reproducible_disjoint_materials_and_episode_counts(self):
        exclusions = [[.8, 1, .9], [.8, .03, .9], [.2, 1, .9], [.2, .03, .9]]
        manifest = make_splits(exclusions)
        self.assertEqual(manifest, make_splits(exclusions))
        self.assertEqual(validate_splits(manifest), {"train": 24, "validation": 6, "test": 8})
        self.assertEqual({split: sum(row["split"] == split for row in manifest["episodes"])
                          for split in ("train", "validation", "test")}, {"train": 144, "validation": 36, "test": 16})
        manifest["materials"][-1]["stiffness"] = manifest["materials"][0]["stiffness"]
        with self.assertRaises(ValueError):
            validate_splits(manifest)

    def test_fold_pilot_has_shared_trajectories_and_fixed_shear(self):
        spec = importlib.util.spec_from_file_location("fold_pilot", ROOT / "scripts/fold_pilot.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        plan = json.loads((ROOT / "configs/fold_pilot.json").read_text())
        base = json.loads((ROOT / "configs/probe_visual.json").read_text())
        configs = module.pilot_configs(plan, base, 0)
        self.assertEqual(len(configs), 16)
        self.assertEqual(len({json.dumps(settings["trajectory"], sort_keys=True) for _, _, settings in configs}), 4)
        self.assertTrue(all(settings["shear_stiffness"] == .9 for _, _, settings in configs))
        self.assertEqual(module.ranking_summary([])["status"], "incomplete")


@unittest.skipUnless(HAS_TORCH, "Install requirements.learning.txt to run learning tests")
class LearningTests(unittest.TestCase):
    def test_embedding_shapes_and_gradient_flow(self):
        import torch
        from cloth_transfer.models.material_encoder import MaterialEncoder, vicreg
        torch.manual_seed(4)
        model = MaterialEncoder()
        first = model(torch.randn(4, 32, 1920))
        second = model(torch.randn(4, 32, 1920))
        self.assertEqual(tuple(first.shape), (4, 8))
        loss, metrics = vicreg(first, second)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters()))

    def test_collapse_and_redundancy_are_penalized(self):
        import torch
        from cloth_transfer.models.material_encoder import vicreg
        collapsed = torch.zeros(8, 8)
        loss, metrics = vicreg(collapsed, collapsed)
        self.assertEqual(float(metrics["agreement"]), 0)
        self.assertGreater(float(metrics["variance_penalty"]), .9)
        redundant = torch.arange(8).float()[:, None].repeat(1, 8)
        loss, metrics = vicreg(redundant, redundant)
        self.assertGreater(float(metrics["covariance_penalty"]), 0)
        with self.assertRaises(ValueError):
            vicreg(collapsed[:1], collapsed[:1])

    def test_spatial_token_order_and_cache_identity(self):
        import torch
        from cloth_transfer.data.features import pool_tokens, cache_key, appearance
        patches = torch.arange(16).float()[None, :, None].expand(1, 16, 384)
        features = pool_tokens({"x_norm_clstoken": torch.zeros(1, 384), "x_norm_patchtokens": patches})
        self.assertEqual(tuple(features.shape), (1, 1920))
        self.assertEqual(features[0, 384::384].tolist(), [2.5, 4.5, 10.5, 12.5])
        self.assertNotEqual(cache_key({"checkpoint": "a"}), cache_key({"checkpoint": "b"}))
        self.assertEqual(appearance(7), appearance(7))
        self.assertNotEqual(appearance(7), appearance(8))

    def test_frozen_extraction_uses_rgb_frames_only(self):
        import torch
        from PIL import Image
        from cloth_transfer.data.features import encode_clip, appearance
        class FixtureBackbone(torch.nn.Module):
            def forward_features(self, images):
                self.training_seen = self.training
                self.gradients_seen = torch.is_grad_enabled()
                values = images.mean(dim=(1, 2, 3))[:, None]
                return {"x_norm_clstoken": values.expand(-1, 384),
                        "x_norm_patchtokens": values[:, None].expand(-1, 256, 384)}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rgb.png"
            Image.new("RGB", (480, 480), color=(255, 80, 0)).save(path)
            model = FixtureBackbone()
            features = encode_clip(model, [path] * 32, appearance(5), "cpu")
            self.assertEqual(features.shape, (32, 1920))
            self.assertFalse(model.training_seen)
            self.assertFalse(model.gradients_seen)

    def test_training_cli_fixture_and_test_rejection(self):
        import numpy as np
        from cloth_transfer.data.features import file_hash
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            generator = np.random.default_rng(42)
            for split in ("train", "validation"):
                for material in range(3):
                    for probe in ("lift", "pull"):
                        identifier = "{}-{}-{}".format(split, material, probe)
                        path = root / (identifier + ".npz")
                        np.savez(path, features=generator.normal(size=(32, 1920)).astype("float32"))
                        records.append({"episode_id": identifier, "material_id": "{}-{}".format(split, material),
                                        "split": split, "probe": probe, "path": path.name, "sha256": file_hash(path)})
            index = root / "index.json"
            index.write_text(json.dumps({"records": records, "synthetic_fixture": True}))
            command = [sys.executable, str(ROOT / "scripts/train_encoder.py"), "--cache-index", str(index),
                       "--output", str(root / "run"), "--epochs", "2"]
            environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            result = subprocess.run(command, capture_output=True, text=True, env=environment)
            self.assertIn(result.returncode, (0, 1), result.stderr)
            history = json.loads((root / "run/history.json").read_text())
            self.assertEqual(len(history), 2)
            if result.returncode:
                self.assertIn("No noncollapsed checkpoint", result.stderr)
            records[0]["split"] = "test"
            index.write_text(json.dumps({"records": records}))
            command[command.index("--output") + 1] = str(root / "rejected")
            result = subprocess.run(command, capture_output=True, text=True, env=environment)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("only train/validation", result.stderr)


if __name__ == "__main__":
    unittest.main()
