"""Generic postcondition tracker, independent from any motion/robot.

A task adapter maps its *verified* completion event (landed, turn_done, ...)
to `event` and provides scalar state features. Captures feature values at the
first event, then exposes drift-from-capture and a persistent postcondition
phase until reset. The completion event itself is distinct from the phase
following it, so no goal budget is reallocated on individual time steps.
"""
from __future__ import annotations
from typing import Mapping
import torch

class CompletionTracker:
    def __init__(self, n: int, device, *, capture_features=()):
        self.n = int(n)
        if self.n < 1:
            raise ValueError('n must be positive')
        self.device = torch.device(device)
        self.capture_features = tuple(capture_features)
        if len(set(self.capture_features)) != len(self.capture_features):
            raise ValueError('Duplicate capture features')
        self.seen = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.age = torch.zeros(n, device=self.device, dtype=torch.long)
        self.snapshots = {}

    def reset(self, idx):
        idx = torch.as_tensor(idx, device=self.device, dtype=torch.long)
        self.seen[idx] = False
        self.age[idx] = 0
        for stored in self.snapshots.values():
            stored[idx] = 0

    def step(self, event: torch.Tensor, features: Mapping[str, torch.Tensor]):
        if not isinstance(event,torch.Tensor) or event.shape != (self.n,) or event.device != self.device:
            raise ValueError('completion event requires [N] tensor on tracker device')
        first = event.bool() & ~self.seen
        after = self.seen.clone()  # excludes event step; includes only subsequent steps
        self.age[:] = torch.where(after, self.age + 1, self.age)
        out = {}
        for name in self.capture_features:
            if name not in features:
                raise ValueError(f'Missing captured feature {name!r}')
            cur = features[name]
            if not isinstance(cur, torch.Tensor) or cur.shape != (self.n,) or cur.device != self.device:
                raise ValueError(f'Captured feature {name!r} requires tensor [N] on tracker device')
            if name not in self.snapshots:
                self.snapshots[name] = torch.zeros_like(cur)
            saved = self.snapshots[name]
            saved[:] = torch.where(first, cur, saved)
            out[f'{name}_drift_after_completion'] = cur - saved
        self.seen |= first
        out['completion_age_steps'] = self.age.to(dtype=torch.float32)
        phases = {'completion': first, 'after_completion': after}
        return phases, out
