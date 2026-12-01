"""CPU tests for the Mimicraft reward engine (no Isaac Lab needed; requires torch).

    python -m unittest discover -s tests -v
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mimickit"))

from envs.reward_engine import JumpRewardAdapter, LayeredReward, validate_jump  # noqa: E402
from envs.reward_engine.features import FeatureBank  # noqa: E402

FOOT_IDS = [11, 14]


def rz(deg):
    x = math.radians(deg) / 2
    return torch.tensor([math.cos(x), 0, 0, math.sin(x)])


def frame_sources(yaw=90, body_yaw=120, contact=1, foot_x=.3):
    return {"root_pos": torch.tensor([[1., 2., .8]]),
            "root_vel": torch.tensor([[1., 0., 0.]]),
            "root_rot": rz(yaw)[None, :],
            "body_pos": torch.tensor([[[0., 0., 0.], [foot_x, 0., 0.], [0., 0., 0.]]]),
            "body_rot": torch.stack((rz(yaw), rz(body_yaw), rz(90)), 0)[None, :, :],
            "contact_forces": torch.tensor([[[0., 0., 0.], [0., 0., contact], [0., 0., contact]]])}


def example_spec():
    return {"version": 42, "name": "test", "base_motion": "jump", "style_beta": 0,
            "goal_terms": [{"name": "g", "feature": "root_dx_m", "operator": "match", "target": 1., "sigma": .1,
                            "weight": 1., "phase": "all"}],
            "quality_terms": [], "style_terms": [], "quality_constraints": [], "event_rules": [],
            "external_features": [], "feature_bindings": {}}


class Geometry(unittest.TestCase):
    def test_local_heading_and_relative_yaw(self):
        bank = FeatureBank(1, "cpu", {
            "forward": {"kind": "root_velocity_axis", "frame": "heading_current", "axis": "x"},
            "side": {"kind": "root_velocity_axis", "frame": "heading_current", "axis": "y"},
            "foot_yaw": {"kind": "body_relative_heading_yaw_rad", "a": "foot_r"},
            "feet_yaw": {"kind": "body_yaw_difference_rad", "a": "foot_r", "b": "foot_l"},
            "slip": {"kind": "body_contact_slip_step_m", "a": "foot_r"}},
            rig={"bodies": {"foot_r": 1, "foot_l": 2}}, frame={"quat_order": "wxyz", "forward_axis": "x"})
        f = bank.step(frame_sources())
        self.assertAlmostEqual(f["forward"].item(), 0, places=5)
        self.assertAlmostEqual(f["side"].item(), -1, places=5)
        self.assertAlmostEqual(f["foot_yaw"].item(), math.radians(30), places=5)
        self.assertAlmostEqual(f["feet_yaw"].item(), math.radians(30), places=5)
        self.assertEqual(f["slip"].item(), 0.)
        s = frame_sources(foot_x=.35)
        self.assertAlmostEqual(bank.step(s)["slip"].item(), .05, places=5)
        bank.reset([0])
        self.assertEqual(bank.step(s)["slip"].item(), 0.)

    def test_initial_heading_differs_from_current(self):
        b = FeatureBank(1, "cpu", {"local_x": {"kind": "root_delta_axis", "frame": "heading_initial", "axis": "x"},
                                   "current_x": {"kind": "root_delta_axis", "frame": "heading_current", "axis": "x"}},
                        frame={"quat_order": "wxyz", "forward_axis": "x"})
        start = frame_sources(yaw=0)
        start["root_pos"] = torch.tensor([[0., 0., .8]])
        b.step(start)
        moved = frame_sources(yaw=90)
        moved["root_pos"] = torch.tensor([[1., 0., .8]])
        val = b.step(moved)
        self.assertAlmostEqual(val["local_x"].item(), 1., places=5)
        self.assertAlmostEqual(val["current_x"].item(), 0., places=5)

    def test_xyzw_convention(self):
        b = FeatureBank(1, "cpu", {"v": {"kind": "root_velocity_axis", "frame": "heading_current", "axis": "x"}},
                        frame={"quat_order": "xyzw", "forward_axis": "x"})
        r = frame_sources(yaw=90)
        r["root_rot"] = torch.tensor([[0., 0., math.sqrt(.5), math.sqrt(.5)]])
        self.assertAlmostEqual(b.step(r)["v"].item(), 0, places=5)

    def test_missing_rig_frame_or_body_rejected(self):
        defs = {"foot": {"kind": "body_relative_heading_yaw_rad", "a": "missing"}}
        with self.assertRaisesRegex(ValueError, "rig_frame"):
            FeatureBank(1, "cpu", defs)
        b = FeatureBank(1, "cpu", defs, frame={"quat_order": "xyzw", "forward_axis": "x"})
        with self.assertRaisesRegex(ValueError, "Unverified body"):
            b.step(frame_sources())

    def test_slip_requires_continuous_contact(self):
        b = FeatureBank(1, "cpu", {"slip": {"kind": "body_contact_slip_step_m", "a": "foot_r"}},
                        rig={"bodies": {"foot_r": 1}}, frame={"quat_order": "wxyz", "forward_axis": "x"})
        b.step(frame_sources(foot_x=.1))
        self.assertEqual(b.step(frame_sources(foot_x=.5, contact=0))["slip"].item(), 0)
        self.assertEqual(b.step(frame_sources(foot_x=1., contact=1))["slip"].item(), 0)


class Engine(unittest.TestCase):
    def test_goal_match_at_target_is_one(self):
        s = example_spec()
        validate_jump(s)
        r = LayeredReward(s).step({"root_dx_m": torch.tensor([1.])}, {"all": torch.tensor([True])})[0]
        self.assertEqual(r.item(), 1.)

    def test_body_rotation_feature_reaches_quality_penalty(self):
        s = example_spec()
        s["goal_terms"][0].update(feature="root_apex_dz_m", target=0.2)
        s["rig_frame"] = {"quat_order": "wxyz", "forward_axis": "x"}
        s["feature_bindings"] = {"foot_yaw": {"kind": "body_yaw_difference_rad", "a": "right", "b": "left",
                                              "absolute": True}}
        s["quality_terms"] = [{"name": "yaw_quality", "feature": "foot_yaw", "operator": "huber_minimize",
                               "sigma": .2, "weight": .1, "phase": "all"}]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "spec.json"
            path.write_text(json.dumps(s))
            adapter = JumpRewardAdapter(str(path), None, 1, "cpu", [1, 2], body_groups={"right": 1, "left": 2})
            src = frame_sources(0, 30)
            _, _, met, features, _ = adapter.step(src["root_pos"], src["contact_forces"], body_pos=src["body_pos"],
                                                  root_vel=src["root_vel"], root_rot=src["root_rot"],
                                                  body_rot=src["body_rot"])
            self.assertGreater(features["foot_yaw"].item(), 0.3)
            self.assertGreater(met["quality_penalty"].item(), 0.01)


class RepositorySpecs(unittest.TestCase):
    """Every spec shipped in specs/ must build with the env settings it is trained with."""

    def test_all_specs_build(self):
        import yaml
        profile = ROOT / "specs/profiles/jump_baseline.json"
        commands = json.loads((ROOT / "specs/commands.json").read_text(encoding="utf-8"))
        self.assertEqual(len(commands), 7)
        for c in commands:
            with self.subTest(c["id"]):
                cfg = yaml.safe_load((ROOT / c["env"]).read_text(encoding="utf-8"))
                self.assertEqual(cfg["task_spec_file"], c["spec"])
                adapter = JumpRewardAdapter(str(ROOT / c["spec"]), str(profile), 2, "cpu", FOOT_IDS,
                                            style_beta=cfg["task_style_beta"], body_groups=cfg["task_body_groups"])
                n_bodies = len(cfg["task_body_groups"])
                adapter.step(torch.zeros(2, 3) + torch.tensor([0., 0., .9]), torch.zeros(2, n_bodies, 3),
                             body_pos=torch.zeros(2, n_bodies, 3), root_vel=torch.zeros(2, 3),
                             root_rot=torch.tensor([[0., 0., 0., 1.]]).repeat(2, 1),
                             body_rot=torch.tensor([0., 0., 0., 1.]).repeat(2, n_bodies, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
