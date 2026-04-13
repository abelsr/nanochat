from __future__ import annotations

import math


class LRScheduler:
    def __init__(
        self,
        warmup_steps: int = 40,
        warmdown_ratio: float = 0.65,
        final_lr_frac: float = 0.05,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.warmdown_ratio = warmdown_ratio
        self.final_lr_frac = final_lr_frac

    def get_lr_multiplier(
        self, step_or_progress: float, total_steps: int | None = None
    ) -> float:
        if total_steps is not None:
            warmup_iters = self.warmup_steps
            warmdown_iters = round(self.warmdown_ratio * total_steps)
            if step_or_progress < warmup_iters:
                return (step_or_progress + 1) / warmup_iters
            elif step_or_progress <= total_steps - warmdown_iters:
                return 1.0
            else:
                progress = (total_steps - step_or_progress) / warmdown_iters
                return progress * 1.0 + (1 - progress) * self.final_lr_frac
        else:
            progress = step_or_progress
            warmup_ratio = self.warmup_steps if self.warmup_steps < 1 else 0.0
            if isinstance(self.warmup_steps, float) and self.warmup_steps < 1:
                warmup_ratio = self.warmup_steps
            if warmup_ratio > 0 and progress < warmup_ratio:
                return (progress + 1e-8) / warmup_ratio
            elif progress <= 1.0 - self.warmdown_ratio:
                return 1.0
            else:
                decay = (progress - (1.0 - self.warmdown_ratio)) / self.warmdown_ratio
                return (1 - decay) * 1.0 + decay * self.final_lr_frac


class MuonMomentumScheduler:
    def __init__(
        self,
        warmup_steps: int = 400,
        base_momentum: float = 0.85,
        target_momentum: float = 0.97,
        final_momentum: float = 0.90,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.base_momentum = base_momentum
        self.target_momentum = target_momentum
        self.final_momentum = final_momentum

    def get_momentum(self, step: int, total_steps: int | None = None) -> float:
        if step < self.warmup_steps:
            frac = step / self.warmup_steps
            return (1 - frac) * self.base_momentum + frac * self.target_momentum
        if total_steps is not None:
            warmdown_iters = round(0.65 * total_steps)
            warmdown_start = total_steps - warmdown_iters
            if step >= warmdown_start:
                progress = (step - warmdown_start) / warmdown_iters
                return (
                    self.target_momentum * (1 - progress)
                    + self.final_momentum * progress
                )
        return self.target_momentum


class WeightDecayScheduler:
    def __init__(self, initial_weight_decay: float = 0.28) -> None:
        self.initial_weight_decay = initial_weight_decay

    def get_weight_decay(self, step: int, total_steps: int) -> float:
        return (
            self.initial_weight_decay
            * 0.5
            * (1 + math.cos(math.pi * step / total_steps))
        )
