"""Mimicraft reward engine.

A natural-language command is turned (by an LLM) into a JSON reward spec. This
package validates the spec and evaluates it every control step as a Task reward:

    task = (1 - style_beta) * Goal + style_beta * Style - Quality

The environment blends it with the original DeepMimic imitation reward
(``task_mimic_w * mimic + task_task_w * task``). See docs/reward_spec.md.
"""
from .core import LayeredReward
from .jump_adapter import JumpRewardAdapter
from .schema import validate_jump

__all__ = ["LayeredReward", "JumpRewardAdapter", "validate_jump"]
