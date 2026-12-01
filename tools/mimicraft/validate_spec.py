#!/usr/bin/env python3
"""Validate a Mimicraft reward spec (JSON) without a simulator.

Checks the spec schema, then builds the jump reward adapter on CPU exactly as the
environment does (built-in sensors, feature bindings, phases, events), so a spec
written by an LLM fails here instead of at the start of training.

  python tools/mimicraft/validate_spec.py specs/06_arms_forward.json
  python tools/mimicraft/validate_spec.py specs/*.json --env data/envs/mimicraft/06_arms_forward_env.yaml
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mimickit"))

# body index layout of data/assets/humanoid/humanoid.xml (same as task_body_groups in the env configs)
HUMANOID_BODIES = {"pelvis": 0, "torso": 1, "head": 2, "right_upper_arm": 3, "right_lower_arm": 4, "right_hand": 5,
                   "left_upper_arm": 6, "left_lower_arm": 7, "left_hand": 8, "right_thigh": 9, "right_shin": 10,
                   "right_foot": 11, "left_thigh": 12, "left_shin": 13, "left_foot": 14}
FOOT_IDS = [HUMANOID_BODIES["right_foot"], HUMANOID_BODIES["left_foot"]]


def describe(spec):
    print("  command : {}".format(spec.get("command", "(none)")))
    for group in ("goal_terms", "quality_terms", "style_terms"):
        for t in spec.get(group, []):
            print("  {:<13} {:<34} {:<26} {:<18} w={:<6} phase={}".format(
                group[:-6], t["name"], t["feature"], t["operator"], t.get("weight"), json.dumps(t.get("phase"))))
    for r in spec.get("event_rules", []):
        print("  event         {:<34} {}".format(r["name"], r.get("feature")))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("specs", nargs="+")
    p.add_argument("--profile", default=str(ROOT / "specs/profiles/jump_baseline.json"))
    p.add_argument("--env", default=None, help="env config to read task_body_groups / task_style_beta from")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    from envs.reward_engine import JumpRewardAdapter

    bodies, beta = HUMANOID_BODIES, None
    if a.env:
        import yaml
        cfg = yaml.safe_load(Path(a.env).read_text(encoding="utf-8"))
        bodies = cfg.get("task_body_groups", bodies)
        beta = cfg.get("task_style_beta")

    failed = 0
    for path in a.specs:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        style_beta = float(beta if beta is not None else spec.get("style_beta", 0.0))
        try:
            JumpRewardAdapter(spec_path=path, profile_path=a.profile, n=1, device="cpu", foot_ids=FOOT_IDS,
                              style_beta=style_beta, body_groups=bodies)
        except Exception as e:  # noqa: BLE001 - report every failure with its message
            failed += 1
            print("[FAIL] {}: {}".format(path, e))
            continue
        print("[OK]   {}".format(path))
        if not a.quiet:
            describe(spec)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
