"""Regression checks for the legacy pilot join, per-material splits and decision metrics."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from cloth_transfer.data.throws import (PRE_THROW, STIFFNESS, check_plan, make_plan, probe_frames,
                                       read, save_new, throw_dir)
from throw_data import prepare


def make_records(root, plan):
    """Illustrative labels and RGB bytes for tests only; no simulator is involved."""
    for n, (mat, spec) in enumerate(plan["materials"].items()):
        physical = dict(zip(STIFFNESS, spec["stiffness"]))
        for i, dx in enumerate(plan["initial_x_offsets"]):
            for a, speed in plan["actions"].items():
                dest = throw_dir(root/"throws", plan, mat, i, a)
                offset = (speed - .4) * .2 + n * .005 + dx
                save_new(dest/"manifest.json", dict(status="completed", settings=physical, material=mat,
                         action=a, nominal_speed=speed, release_height=.42, run_up=.12, timestep=.01,
                         target_center_x=.12, final_center_x=.12 + offset, settled=True,
                         center_error_widths=abs(offset)/.30, particle_error_widths=.2,
                         initial_x_offset=dx, forward_travel_to_floor_threshold=speed*.08))
                image = dest/PRE_THROW
                image.parent.mkdir()
                image.write_bytes(b"synthetic photo")
        pairs = plan["source_probe_pairs"] if spec["split"] == "train" else 1
        for j in range(pairs):
            for k in ("lift", "pull"):
                dest = root/"probes"/mat/("pair-%02d" % j)/k
                frames = [dict(path="frames/%05d.png" % t, time=3.22*t/31) for t in range(32)]
                save_new(dest/"manifest.json", dict(status="completed", valid=True, probe=k,
                    protocol=dict(version="probe-smoke-v2-fixed-targets-rgb-only"),
                    model_input_policy="ordered_rgb_only_no_commands_or_metadata",
                    settings=physical, frames=frames, commands_sha256="test-"+k))
                save_new(dest/"model_frames.json", dict(rgb_frames=[f["path"] for f in frames]))
                (dest/"frames").mkdir()
                for f in frames:
                    (dest/f["path"]).write_bytes(b"synthetic clip")


def index_args(root, part):
    return SimpleNamespace(partition=part, output=root/(part+".json"), throws=root/"throws",
                           probes=root/"probes", probe_pair=[])


class ThrowDataTests(unittest.TestCase):
    def test_study_has_38_disjoint_materials_and_excludes_pilot(self):
        plan = make_plan(False)
        check_plan(plan)
        study = {tuple(s["stiffness"]) for s in plan["materials"].values()}
        self.assertEqual(len(study), 38)
        self.assertFalse(any(tuple(s["stiffness"]) in study for s in make_plan(True)["materials"].values()))
        plan["materials"]["m37"]["stiffness"] = plan["materials"]["m00"]["stiffness"]
        with self.assertRaises(ValueError):
            check_plan(plan)

    def test_pilot_read_signed_label_and_common_image(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_plan(True)
            make_records(root, plan)
            # The first six-throw Oscar job predates explicit start-offset metadata.
            path = root/"throws/firm/drop/manifest.json"
            data = read(path)
            del data["initial_x_offset"]
            path.write_text(json.dumps(data))
            prepare(index_args(root, "pilot"), plan)
            index = read(root/"pilot.json")
            self.assertAlmostEqual(index["rows"][0]["offset"], -.08)
            self.assertEqual(len(index["clips"]), 4)
            for row in index["rows"]:
                self.assertTrue(Path(row["image"]).as_posix().endswith("/drop/" + PRE_THROW))

    def test_bad_probe_join_and_allowlist_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_plan(True)
            make_records(root, plan)
            episode = root/"probes/firm/pair-00/lift"
            with self.assertRaises(ValueError):
                probe_frames(episode, "lift", plan["materials"]["bend_soft"]["stiffness"])
            manifest = read(episode/"model_frames.json")
            manifest["rgb_frames"].reverse()
            (episode/"model_frames.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                prepare(index_args(root, "pilot"), plan)

    def test_fit_preparation_never_opens_test_outcomes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_plan(False)
            plan["materials"] = {k:plan["materials"][k] for k in ("m00", "m24", "m30")}
            make_records(root, plan)
            (root/"throws/m30/start-00/drop/manifest.json").unlink()
            prepare(index_args(root, "fit"), plan)
            self.assertEqual({r["split"] for r in read(root/"fit.json")["rows"]}, {"train", "validation"})
            with self.assertRaises(FileNotFoundError):
                prepare(index_args(root, "test"), plan)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires learning environment")
class ThrowModelTests(unittest.TestCase):
    def test_selection_uses_absolute_predicted_offset(self):
        from train_throw import report
        rows = [dict(material="m", start=0, action=str(i), speed=i/10, settled=True, offset=y,
                     center_error_widths=abs(y)) for i, y in enumerate([-.4, .02, .3])]
        metrics = report(rows, [-.5, -.01, .2], "0")
        self.assertEqual(metrics["selections"][0]["selected"], "1")
        self.assertAlmostEqual(metrics["selected_center_error_widths"], .02)

    def test_held_out_evaluator_rejects_pilot_checkpoint(self):
        import torch
        from train_throw import evaluate
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_plan(False)
            plan["materials"] = {k:plan["materials"][k] for k in ("m00","m24","m30")}
            make_records(root, plan)
            prepare(index_args(root, "test"), plan)
            torch.save(dict(pilot=True), root/"predictor.pt")
            with self.assertRaisesRegex(ValueError, "Pilot checkpoint"):
                evaluate(SimpleNamespace(checkpoint=root/"predictor.pt"), read(root/"test.json"))
