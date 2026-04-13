from __future__ import annotations

import gc
import time
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist

from nanochat.common import print0, is_ddp_initialized
from nanochat.schedulers import LRScheduler, MuonMomentumScheduler, WeightDecayScheduler


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        total_batch_size: int,
        device_batch_size: int,
        max_seq_len: int,
        num_flops_per_token: int,
        gpu_peak_flops: float,
        lr_scheduler: LRScheduler,
        momentum_scheduler: MuonMomentumScheduler,
        weight_decay_scheduler: Optional[WeightDecayScheduler] = None,
        scaler: Optional[torch.amp.GradScaler] = None,
        wandb_run: Any = None,
        ddp_world_size: int = 1,
        ddp_rank: int = 0,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.total_batch_size = total_batch_size
        self.device_batch_size = device_batch_size
        self.max_seq_len = max_seq_len
        self.num_flops_per_token = num_flops_per_token
        self.gpu_peak_flops = gpu_peak_flops
        self.lr_scheduler = lr_scheduler
        self.momentum_scheduler = momentum_scheduler
        self.weight_decay_scheduler = weight_decay_scheduler
        self.scaler = scaler
        self.wandb_run = wandb_run
        self.ddp_world_size = ddp_world_size
        self.ddp_rank = ddp_rank
        self.master_process = ddp_rank == 0
        self.synchronize = (
            torch.cuda.synchronize if device.type == "cuda" else lambda: None
        )
        self.get_max_memory = (
            torch.cuda.max_memory_allocated if device.type == "cuda" else lambda: 0
        )

        tokens_per_fwdbwd = device_batch_size * max_seq_len
        world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
        if total_batch_size % world_tokens_per_fwdbwd != 0:
            raise ValueError(
                f"total_batch_size ({total_batch_size}) must be divisible by world_tokens_per_fwdbwd ({world_tokens_per_fwdbwd})"
            )
        self.grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
        self.tokens_per_fwdbwd = tokens_per_fwdbwd
        self.world_tokens_per_fwdbwd = world_tokens_per_fwdbwd

        self.smooth_train_loss: float = 0.0
        self.ema_beta: float = 0.9
        self.total_training_time: float = 0.0
        self.min_val_bpb: float = float("inf")

    def train_step(
        self,
        dataloader_iter: Any,
        step: int,
        progress: Optional[float] = None,
        total_steps: Optional[int] = None,
    ) -> tuple[float, float, float, float]:
        """
        Execute one training step: gradient accumulation + optimizer update.
        Returns (train_loss, dt, lrm, mfu).
        """
        self.synchronize()
        t0 = time.time()
        total_loss = 0.0
        for micro_step in range(self.grad_accum_steps):
            batch = next(dataloader_iter)
            x, y = batch[0], batch[1]
            loss = self.model(x, y)
            train_loss = loss.detach()
            total_loss += train_loss.item()
            loss = loss / self.grad_accum_steps
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

        if progress is not None:
            lrm = self.lr_scheduler.get_lr_multiplier(progress)
        elif total_steps is not None:
            lrm = self.lr_scheduler.get_lr_multiplier(
                float(step), total_steps=total_steps
            )
        else:
            lrm = self.lr_scheduler.get_lr_multiplier(float(step))

        muon_momentum = self.momentum_scheduler.get_momentum(
            step, total_steps=total_steps
        )

        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group.get("kind") == "muon":
                group["momentum"] = muon_momentum
                if self.weight_decay_scheduler is not None and total_steps is not None:
                    group["weight_decay"] = (
                        self.weight_decay_scheduler.get_weight_decay(step, total_steps)
                    )

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            if is_ddp_initialized():
                for v in self.scaler._found_inf_per_device(self.optimizer).values():
                    dist.all_reduce(v, op=dist.ReduceOp.MAX)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.model.zero_grad(set_to_none=True)

        self.synchronize()
        t1 = time.time()
        dt = t1 - t0

        avg_loss = total_loss / self.grad_accum_steps
        self.smooth_train_loss = (
            self.ema_beta * self.smooth_train_loss + (1 - self.ema_beta) * avg_loss
        )
        tok_per_sec = int(self.total_batch_size / dt) if dt > 0 else 0
        flops_per_sec = (
            self.num_flops_per_token * self.total_batch_size / dt if dt > 0 else 0
        )
        mfu = (
            100 * flops_per_sec / (self.gpu_peak_flops * self.ddp_world_size)
            if self.gpu_peak_flops != float("inf")
            else 0.0
        )

        return avg_loss, dt, lrm, mfu

    def log_step(
        self,
        step: int,
        dt: float,
        lrm: float,
        mfu: float,
        progress: float,
        epoch_info: str = "",
        log_every: int = 100,
    ) -> None:
        debiased_smooth_loss = self.smooth_train_loss / (
            1 - self.ema_beta ** (step + 1)
        )
        pct_done = 100 * progress
        tok_per_sec = int(self.total_batch_size / dt) if dt > 0 else 0
        if step > 10:
            self.total_training_time += dt
        print0(
            f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | {epoch_info} | total time: {self.total_training_time / 60:.2f}m"
        )
        if step % log_every == 0 and self.wandb_run is not None:
            flops_so_far = self.num_flops_per_token * self.total_batch_size * step
            self.wandb_run.log(
                {
                    "step": step,
                    "total_training_flops": flops_so_far,
                    "total_training_time": self.total_training_time,
                    "train/loss": debiased_smooth_loss,
                    "train/lrm": lrm,
                    "train/dt": dt,
                    "train/tok_per_sec": tok_per_sec,
                    "train/mfu": mfu,
                }
            )

    def manage_gc(self, step: int, first_step_of_run: bool = False) -> None:
        if first_step_of_run:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif step % 5000 == 0:
            gc.collect()

    def summary(self) -> None:
        max_mem = self.get_max_memory() / 1024 / 1024
        print0(f"Peak memory usage: {max_mem:.2f}MiB")
        print0(f"Total training time: {self.total_training_time / 60:.2f}m")
        if self.min_val_bpb != float("inf"):
            print0(f"Minimum validation bpb: {self.min_val_bpb:.6f}")
