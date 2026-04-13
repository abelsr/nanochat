from __future__ import annotations

from typing import Union

import torch
from torch import nn

from nanochat.common import get_dist_info, print0
from nanochat.config import OptimizerConfig
from nanochat.gpt import GPT
from nanochat.optim import MuonAdamW, DistMuonAdamW


def create_optimizer(
    model: GPT,
    config: OptimizerConfig,
    batch_lr_scale: float = 1.0,
    weight_decay_override: float | None = None,
) -> Union[MuonAdamW, DistMuonAdamW]:
    model_dim = model.config.n_embd
    ddp, rank, local_rank, world_size = get_dist_info()

    matrix_params = list(model.transformer.h.parameters())
    value_embeds_params = list(model.value_embeds.parameters())
    embedding_params = list(model.transformer.wte.parameters())
    lm_head_params = list(model.lm_head.parameters())
    resid_params = [model.resid_lambdas]
    x0_params = [model.x0_lambdas]
    smear_params = [model.smear_gate.weight, model.smear_lambda, model.backout_lambda]
    total_counted = (
        len(matrix_params)
        + len(embedding_params)
        + len(lm_head_params)
        + len(value_embeds_params)
        + len(resid_params)
        + len(x0_params)
        + len(smear_params)
    )
    if total_counted != len(list(model.parameters())):
        raise RuntimeError(
            f"Parameter group count mismatch: {total_counted} grouped vs {len(list(model.parameters()))} total"
        )

    dmodel_lr_scale = (model_dim / config.dmodel_ref) ** -0.5
    print0(
        f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/{config.dmodel_ref}) = {dmodel_lr_scale:.6f}"
    )

    wd = (
        weight_decay_override
        if weight_decay_override is not None
        else config.weight_decay
    )

    param_groups = [
        dict(
            kind="adamw",
            params=lm_head_params,
            lr=config.unembedding_lr * dmodel_lr_scale * batch_lr_scale,
            betas=config.lm_head.betas,
            eps=config.lm_head.eps,
            weight_decay=config.lm_head.weight_decay,
        ),
        dict(
            kind="adamw",
            params=embedding_params,
            lr=config.embedding_lr * dmodel_lr_scale * batch_lr_scale,
            betas=config.wte.betas,
            eps=config.wte.eps,
            weight_decay=config.wte.weight_decay,
        ),
        dict(
            kind="adamw",
            params=value_embeds_params,
            lr=config.embedding_lr
            * dmodel_lr_scale
            * batch_lr_scale
            * config.value_embeds_lr_fraction,
            betas=config.value_embeds.betas,
            eps=config.value_embeds.eps,
            weight_decay=config.value_embeds.weight_decay,
        ),
        dict(
            kind="adamw",
            params=resid_params,
            lr=config.scalar_lr * config.resid_lambdas_lr_fraction * batch_lr_scale,
            betas=config.resid_lambdas.betas,
            eps=config.resid_lambdas.eps,
            weight_decay=config.resid_lambdas.weight_decay,
        ),
        dict(
            kind="adamw",
            params=x0_params,
            lr=config.scalar_lr * batch_lr_scale,
            betas=config.x0_lambdas.betas,
            eps=config.x0_lambdas.eps,
            weight_decay=config.x0_lambdas.weight_decay,
        ),
        dict(
            kind="adamw",
            params=smear_params,
            lr=config.smear_lr * batch_lr_scale,
            betas=config.smear.betas,
            eps=config.smear.eps,
            weight_decay=config.smear.weight_decay,
        ),
    ]
    for shape in sorted({p.shape for p in matrix_params}):
        group_params = [p for p in matrix_params if p.shape == shape]
        param_groups.append(
            dict(
                kind="muon",
                params=group_params,
                lr=config.matrix_lr * batch_lr_scale,
                momentum=config.muon_momentum,
                ns_steps=config.muon_ns_steps,
                beta2=config.muon_beta2,
                weight_decay=wd,
            )
        )

    Factory = DistMuonAdamW if ddp else MuonAdamW
    optimizer = Factory(param_groups)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer
