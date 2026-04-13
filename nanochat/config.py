from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator, model_validator


class GPTConfig(BaseModel):
    model_config = {"extra": "ignore"}

    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"
    softcap: float = 15.0
    attention_scale: float = 1.2
    rotary_base: float = 100_000.0
    rotary_cache_multiplier: int = 10
    ve_gate_channels: int = 12
    smear_gate_dim: int = 24
    resid_lambda_start: float = 1.15
    resid_lambda_decay: float = 0.10
    x0_lambda_start: float = 0.20
    x0_lambda_decay: float = 0.15
    backout_lambda_init: float = 0.2
    embedding_init_std: float = 0.8
    lm_head_init_std: float = 0.001
    mlp_fc_init_scale: float = 0.4

    @field_validator("n_embd")
    @classmethod
    def n_embd_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"n_embd must be positive, got {v}")
        return v

    @field_validator("n_layer")
    @classmethod
    def n_layer_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"n_layer must be positive, got {v}")
        return v

    @field_validator("window_pattern")
    @classmethod
    def valid_window_pattern(cls, v: str) -> str:
        v = v.upper()
        if not all(c in "SL" for c in v):
            raise ValueError(f"window_pattern must contain only 'S' and 'L', got '{v}'")
        if len(v) == 0:
            raise ValueError("window_pattern must not be empty")
        return v

    @model_validator(mode="after")
    def check_divisibility(self) -> GPTConfig:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        if self.n_kv_head <= 0 or self.n_kv_head > self.n_head:
            raise ValueError(
                f"n_kv_head must be in [1, {self.n_head}], got {self.n_kv_head}"
            )
        return self

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def kv_dim(self) -> int:
        return self.n_kv_head * self.head_dim


class AdamWGroupConfig(BaseModel):
    betas: tuple[float, float] = (0.8, 0.96)
    eps: float = 1e-10
    weight_decay: float = 0.01


class OptimizerConfig(BaseModel):
    unembedding_lr: float = 0.004
    embedding_lr: float = 0.2
    matrix_lr: float = 0.02
    scalar_lr: float = 0.5
    weight_decay: float = 0.28
    dmodel_ref: int = 768
    lm_head: AdamWGroupConfig = AdamWGroupConfig(betas=(0.8, 0.96), weight_decay=0.01)
    wte: AdamWGroupConfig = AdamWGroupConfig(betas=(0.8, 0.995), weight_decay=0.001)
    value_embeds: AdamWGroupConfig = AdamWGroupConfig(
        betas=(0.8, 0.995), weight_decay=0.01
    )
    value_embeds_lr_fraction: float = 0.5
    resid_lambdas: AdamWGroupConfig = AdamWGroupConfig(
        betas=(0.8, 0.95), weight_decay=0.05
    )
    resid_lambdas_lr_fraction: float = 0.01
    x0_lambdas: AdamWGroupConfig = AdamWGroupConfig(
        betas=(0.96, 0.95), weight_decay=0.0
    )
    smear: AdamWGroupConfig = AdamWGroupConfig(betas=(0.8, 0.95), weight_decay=0.0)
    smear_lr: float = 0.2
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_beta2: float = 0.9


class SchedulerConfig(BaseModel):
    warmup_steps: int = 40
    warmdown_ratio: float = 0.65
    final_lr_frac: float = 0.05
    muon_warmup_steps: int = 400
    muon_base_momentum: float = 0.85
    muon_target_momentum: float = 0.97
    muon_final_momentum: float = 0.90


class EvalConfig(BaseModel):
    eval_every: int = 250
    eval_tokens: int = 80 * 524288
    core_metric_every: int = 2000
    core_metric_max_per_task: int = 500
    sample_every: int = 2000
    save_every: int = -1


class TrainConfig(BaseModel):
    depth: int = 20
    aspect_ratio: int = 64
    head_dim: int = 128
    max_seq_len: int = 2048
    window_pattern: str = "SSSL"
    device_batch_size: int = 32
    total_batch_size: int = -1
    target_param_data_ratio: float = 12.0
    num_iterations: int = -1
    target_flops: float = -1.0
    run: str = "dummy"
    device_type: str = ""
    fp8: bool = False
    fp8_recipe: Literal["rowwise", "tensorwise"] = "tensorwise"
    model_tag: str | None = None
    resume_from_step: int = -1
    gpt: GPTConfig = GPTConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    scheduler: SchedulerConfig = SchedulerConfig()
    eval: EvalConfig = EvalConfig()

    @field_validator("depth")
    @classmethod
    def depth_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"depth must be positive, got {v}")
        return v

    @model_validator(mode="after")
    def compute_gpt_config(self) -> TrainConfig:
        if self.gpt.n_layer == 12 and self.gpt.n_embd == 768:
            base_dim = self.depth * self.aspect_ratio
            model_dim = (
                (base_dim + self.head_dim - 1) // self.head_dim
            ) * self.head_dim
            num_heads = model_dim // self.head_dim
            self.gpt.n_layer = self.depth
            self.gpt.n_head = num_heads
            self.gpt.n_kv_head = num_heads
            self.gpt.n_embd = model_dim
            self.gpt.sequence_len = self.max_seq_len
            self.gpt.window_pattern = self.window_pattern
        return self


class SFTConfig(BaseModel):
    run: str = "dummy"
    device_type: str = ""
    model_tag: str | None = None
    model_step: int | None = None
    load_optimizer: bool = True
    max_seq_len: int | None = None
    device_batch_size: int | None = None
    total_batch_size: int | None = None
    embedding_lr: float | None = None
    unembedding_lr: float | None = None
    matrix_lr: float | None = None
    init_lr_frac: float = 0.8
    warmup_ratio: float = 0.0
    warmdown_ratio: float = 0.5
    final_lr_frac: float = 0.0
    num_iterations: int = -1
    mmlu_epochs: int = 3
    gsm8k_epochs: int = 4
    eval_every: int = 200
    eval_tokens: int = 40 * 524288
    chatcore_every: int = 200
    chatcore_max_cat: int = -1
    chatcore_max_sample: int = 24
    optimizer: OptimizerConfig = OptimizerConfig()


class RLConfig(BaseModel):
    run: str = "dummy"
    device_type: str = ""
    model_tag: str | None = None
    model_step: int | None = None
    device_batch_size: int = 8
    examples_per_step: int = 16
    num_samples: int = 16
    num_epochs: int = 1
    max_new_tokens: int = 256
    temperature: float = 1.0
    top_k: int = 50
    embedding_lr: float = 0.2
    unembedding_lr: float = 0.004
    matrix_lr: float = 0.02
    weight_decay: float = 0.0
    init_lr_frac: float = 0.05
    eval_every: int = 60
    eval_examples: int = 400
    save_every: int = 60
    optimizer: OptimizerConfig = OptimizerConfig()
