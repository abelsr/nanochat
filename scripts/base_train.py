"""
Train model. From root directory of the project, run as:

python -m scripts.base_train

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train

If you are only on CPU/Macbook, you'll want to train a much much smaller LLM. Example:
python -m scripts.base_train --depth=4 --max-seq-len=512 --device-batch-size=1 --eval-tokens=512 --core-metric-every=-1 --total-batch-size=512 --num-iterations=20
"""

import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import json
import time
import math
import argparse
from dataclasses import asdict
from contextlib import contextmanager

import wandb
import torch
import torch.distributed as dist

from nanochat.config import GPTConfig, OptimizerConfig
from nanochat.gpt import GPT, Linear
from nanochat.optimizer_config import create_optimizer
from nanochat.schedulers import LRScheduler, MuonMomentumScheduler, WeightDecayScheduler
from nanochat.trainer import Trainer
from nanochat.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.common import (
    compute_init,
    compute_cleanup,
    print0,
    DummyWandb,
    print_banner,
    get_base_dir,
    autodetect_device_type,
    get_peak_flops,
    COMPUTE_DTYPE,
    COMPUTE_DTYPE_REASON,
    is_ddp_initialized,
)
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3
from scripts.base_eval import evaluate_core

print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Pretrain base model")
parser.add_argument(
    "--run",
    type=str,
    default="dummy",
    help="wandb run name ('dummy' disables wandb logging)",
)
parser.add_argument(
    "--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)"
)
parser.add_argument(
    "--fp8",
    action="store_true",
    help="enable FP8 training (requires H100+ GPU and torchao)",
)
parser.add_argument(
    "--fp8-recipe",
    type=str,
    default="tensorwise",
    choices=["rowwise", "tensorwise"],
    help="FP8 scaling recipe",
)
parser.add_argument(
    "--depth", type=int, default=20, help="depth of the Transformer model"
)
parser.add_argument(
    "--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio"
)
parser.add_argument(
    "--head-dim", type=int, default=128, help="target head dimension for attention"
)
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
parser.add_argument(
    "--window-pattern",
    type=str,
    default="SSSL",
    help="sliding window pattern: L=full, S=half context",
)
parser.add_argument(
    "--num-iterations",
    type=int,
    default=-1,
    help="explicit number of optimization steps (-1 = disable)",
)
parser.add_argument(
    "--target-flops",
    type=float,
    default=-1.0,
    help="calculate num_iterations to reach target_flops (-1 = disable)",
)
parser.add_argument(
    "--target-param-data-ratio",
    type=float,
    default=12,
    help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)",
)
parser.add_argument(
    "--device-batch-size", type=int, default=32, help="per-device batch size"
)
parser.add_argument(
    "--total-batch-size",
    type=int,
    default=-1,
    help="total batch size in tokens (-1 = auto-compute optimal)",
)
parser.add_argument(
    "--embedding-lr",
    type=float,
    default=0.3,
    help="learning rate for embedding parameters (Adam)",
)
parser.add_argument(
    "--unembedding-lr",
    type=float,
    default=0.008,
    help="learning rate for unembedding parameters (Adam)",
)
parser.add_argument(
    "--weight-decay",
    type=float,
    default=0.28,
    help="cautious weight decay for the Muon optimizer (for weights)",
)
parser.add_argument(
    "--matrix-lr",
    type=float,
    default=0.02,
    help="learning rate for matrix parameters (Muon)",
)
parser.add_argument(
    "--scalar-lr",
    type=float,
    default=0.5,
    help="learning rate for scalars (resid_lambdas, x0_lambdas)",
)
parser.add_argument(
    "--warmup-steps", type=int, default=40, help="number of steps for LR warmup"
)
parser.add_argument(
    "--warmdown-ratio",
    type=float,
    default=0.65,
    help="ratio of iterations for LR warmdown",
)
parser.add_argument(
    "--final-lr-frac",
    type=float,
    default=0.05,
    help="final LR as fraction of initial LR",
)
parser.add_argument(
    "--resume-from-step",
    type=int,
    default=-1,
    help="resume training from this step (-1 = disable)",
)
parser.add_argument(
    "--eval-every",
    type=int,
    default=250,
    help="evaluate val bpb every N steps (-1 = disable)",
)
parser.add_argument(
    "--eval-tokens",
    type=int,
    default=80 * 524288,
    help="number of tokens to evaluate val loss on",
)
parser.add_argument(
    "--core-metric-every",
    type=int,
    default=2000,
    help="evaluate CORE metric every N steps (-1 = disable)",
)
parser.add_argument(
    "--core-metric-max-per-task",
    type=int,
    default=500,
    help="examples per task for CORE metric",
)
parser.add_argument(
    "--sample-every",
    type=int,
    default=2000,
    help="sample from model every N steps (-1 = disable)",
)
parser.add_argument(
    "--save-every",
    type=int,
    default=-1,
    help="save checkpoints every N steps (-1 = only at end)",
)
parser.add_argument(
    "--model-tag",
    type=str,
    default=None,
    help="override model tag for checkpoint directory name",
)
args = parser.parse_args()
user_config = vars(args).copy()
# -----------------------------------------------------------------------------
# Compute init and wandb logging

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float("inf")
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = (
    DummyWandb()
    if use_dummy_wandb
    else wandb.init(project="nanochat", name=args.run, config=user_config)
)

from nanochat.flash_attention import USE_FA3

using_fa3 = USE_FA3
if using_fa3:
    print0("Using Flash Attention 3 (Hopper GPU detected), efficient, new and awesome.")
else:
    print0("!" * 80)
    if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
        print0(
            f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback"
        )
    else:
        print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback")
    print0("WARNING: Training will be less efficient without FA3")
    if args.window_pattern != "L":
        print0(
            f"WARNING: SDPA has no support for sliding window attention (window_pattern='{args.window_pattern}'). Your GPU utilization will be terrible."
        )
    print0("!" * 80)

# -----------------------------------------------------------------------------
# Tokenizer
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Initialize the Model


def build_model_meta(depth):
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    config = GPTConfig(
        sequence_len=args.max_seq_len,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=args.window_pattern,
    )
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta


model = build_model_meta(args.depth)
model_config = model.config
model_config_kwargs = model_config.model_dump()
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
model.to_empty(device=device)
model.init_weights()

base_dir = get_base_dir()
output_dirname = args.model_tag if args.model_tag else f"d{args.depth}"
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
resuming = args.resume_from_step != -1
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(
        checkpoint_dir,
        args.resume_from_step,
        device,
        load_optimizer=True,
        rank=ddp_rank,
    )
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data

# -----------------------------------------------------------------------------
# FP8 training initialization

if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            return True

        fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
        num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_to_float8_training(
            model, config=fp8_config, module_filter_fn=fp8_module_filter
        )
        num_fp8 = sum(1 for m in model.modules() if "Float8" in type(m).__name__)
        num_skipped = num_linear - num_fp8
        print0(
            f"FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)"
        )


@contextmanager
def disable_fp8(model):
    import torch.nn as nn

    fp8_locations = []
    for name, module in model.named_modules():
        if "Float8" in type(module).__name__:
            if "." in name:
                parent_name, attr_name = name.rsplit(".", 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))
    if not fp8_locations:
        yield
        return
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)
    try:
        yield
    finally:
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)


# -----------------------------------------------------------------------------
# Compile the model

orig_model = model
model = torch.compile(model, dynamic=False)

# -----------------------------------------------------------------------------
# Scaling laws

param_counts = model.num_scaling_params()
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts["total"]
num_flops_per_token = model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")


def get_scaling_params(m):
    params_counts = m.num_scaling_params()
    return params_counts["transformer_matrices"] + params_counts["lm_head"]


num_scaling_params = get_scaling_params(model)
target_tokens = int(args.target_param_data_ratio * num_scaling_params)

d12_ref = build_model_meta(12)
D_REF = args.target_param_data_ratio * get_scaling_params(d12_ref)
B_REF = 2**19

total_batch_size = args.total_batch_size
if total_batch_size == -1:
    batch_size_ratio = target_tokens / D_REF
    predicted_batch_size = B_REF * batch_size_ratio**0.383
    total_batch_size = 2 ** round(math.log2(predicted_batch_size))
    print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

batch_lr_scale = 1.0
batch_ratio = total_batch_size / B_REF
if batch_ratio != 1.0:
    batch_lr_scale = batch_ratio**0.5
    print0(
        f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})"
    )

weight_decay_scaled = (
    args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
)
if weight_decay_scaled != args.weight_decay:
    print0(
        f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}"
    )

# -----------------------------------------------------------------------------
# Initialize the Optimizer using the extracted optimizer_config module

opt_config = OptimizerConfig(
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    matrix_lr=args.matrix_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    weight_decay=args.weight_decay,
)
optimizer = create_optimizer(
    model, opt_config, weight_decay_override=weight_decay_scaled
)

if resuming:
    optimizer.load_state_dict(optimizer_data)
    del optimizer_data

# -----------------------------------------------------------------------------
# GradScaler

scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Initialize the DataLoaders

dataloader_resume_state_dict = (
    None if not resuming else meta_data["dataloader_state_dict"]
)
train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer,
    args.device_batch_size,
    args.max_seq_len,
    split="train",
    device=device,
    resume_state_dict=dataloader_resume_state_dict,
)
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(
    tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device
)
x, y, dataloader_state_dict = next(train_loader)

# -----------------------------------------------------------------------------
# Calculate num_iterations and set up schedulers

if not (
    args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
):
    raise ValueError(
        "No training horizon specified: set --num-iterations, --target-flops, or --target-param-data-ratio"
    )
if args.num_iterations > 0:
    num_iterations = args.num_iterations
    print0(f"Using user-provided number of iterations: {num_iterations:,}")
elif args.target_flops > 0:
    num_iterations = round(args.target_flops / (num_flops_per_token * total_batch_size))
    print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
elif args.target_param_data_ratio > 0:
    num_iterations = target_tokens // total_batch_size
    print0(
        f"Calculated number of iterations from target data:param ratio: {num_iterations:,}"
    )
total_tokens = total_batch_size * num_iterations
print0(f"Total number of training tokens: {total_tokens:,}")
print0(
    f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}"
)
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

lr_scheduler = LRScheduler(
    warmup_steps=args.warmup_steps,
    warmdown_ratio=args.warmdown_ratio,
    final_lr_frac=args.final_lr_frac,
)
momentum_scheduler = MuonMomentumScheduler(
    warmup_steps=400,
    base_momentum=0.85,
    target_momentum=0.97,
    final_momentum=0.90,
)
weight_decay_scheduler = WeightDecayScheduler(initial_weight_decay=weight_decay_scaled)

# -----------------------------------------------------------------------------
# Trainer

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    device=device,
    total_batch_size=total_batch_size,
    device_batch_size=args.device_batch_size,
    max_seq_len=args.max_seq_len,
    num_flops_per_token=num_flops_per_token,
    gpu_peak_flops=gpu_peak_flops,
    lr_scheduler=lr_scheduler,
    momentum_scheduler=momentum_scheduler,
    weight_decay_scheduler=weight_decay_scheduler,
    scaler=scaler,
    wandb_run=wandb_run,
    ddp_world_size=ddp_world_size,
    ddp_rank=ddp_rank,
)

# -----------------------------------------------------------------------------
# Training loop

if not resuming:
    step = 0
    val_bpb = None
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    trainer.min_val_bpb = loop_state["min_val_bpb"]
    trainer.smooth_train_loss = loop_state["smooth_train_loss"]
    trainer.total_training_time = loop_state["total_training_time"]

print0(
    f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {trainer.tokens_per_fwdbwd:,}"
)
print0(f"Tokens / micro-batch: {trainer.world_tokens_per_fwdbwd:,}")
print0(
    f"Total batch size {total_batch_size:,} => gradient accumulation steps: {trainer.grad_accum_steps}"
)

results = {}


class DataloaderIter:
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        return self

    def __next__(self):
        result = next(self.loader)
        x, y, state = result[0], result[1], result[2] if len(result) > 2 else None
        if state is not None:
            global dataloader_state_dict
            dataloader_state_dict = state
        return x, y


dl_iter = DataloaderIter(train_loader)

while True:
    last_step = step == num_iterations
    flops_so_far = num_flops_per_token * total_batch_size * step

    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (
            args.device_batch_size * args.max_seq_len * ddp_world_size
        )
        with disable_fp8(model):
            val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
        if val_bpb < trainer.min_val_bpb:
            trainer.min_val_bpb = val_bpb
        wandb_run.log(
            {
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": trainer.total_training_time,
                "val/bpb": val_bpb,
            }
        )
        model.train()

    if args.core_metric_every > 0 and (
        last_step or (step > 0 and step % args.core_metric_every == 0)
    ):
        model.eval()
        with disable_fp8(orig_model):
            results = evaluate_core(
                orig_model,
                tokenizer,
                device,
                max_per_task=args.core_metric_max_per_task,
            )
        print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
        wandb_run.log(
            {
                "step": step,
                "total_training_flops": flops_so_far,
                "core_metric": results["core_metric"],
                "centered_results": results["centered_results"],
            }
        )
        model.train()

    if (
        args.sample_every > 0
        and master_process
        and (last_step or (step > 0 and step % args.sample_every == 0))
    ):
        model.eval()
        prompts = [
            "The capital of France is",
            "The chemical symbol of gold is",
            "If yesterday was Friday, then tomorrow will be",
            "The opposite of hot is",
            "The planets of the solar system are:",
            "My favorite color is",
            "If 5*x + 3 = 13, then x is",
        ]
        engine = Engine(orig_model, tokenizer)
        for prompt in prompts:
            tokens = tokenizer(prompt, prepend="<|bos|>")
            with disable_fp8(orig_model):
                sample, _ = engine.generate_batch(
                    tokens, num_samples=1, max_tokens=16, temperature=0
                )
            print0(tokenizer.decode(sample[0]))
        model.train()

    if last_step or (
        step > 0
        and step != args.resume_from_step
        and args.save_every > 0
        and step % args.save_every == 0
    ):
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(),
            optimizer.state_dict(),
            {
                "step": step,
                "val_bpb": val_bpb,
                "model_config": model_config_kwargs,
                "user_config": user_config,
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "dataloader_state_dict": dataloader_state_dict,
                "loop_state": {
                    "min_val_bpb": trainer.min_val_bpb,
                    "smooth_train_loss": trainer.smooth_train_loss,
                    "total_training_time": trainer.total_training_time,
                },
            },
            rank=ddp_rank,
        )

    if last_step:
        break

    # -------------------------------------------------------------------------
    # single training step (delegated to Trainer)
    train_loss, dt, lrm, mfu = trainer.train_step(
        dl_iter, step, total_steps=num_iterations
    )

    # Update dataloader state from the global captured in DataloaderIter
    # (the loader yields 3 items, trainer only consumes x,y via DataloaderIter)

    # logging
    progress = step / num_iterations
    epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
    trainer.log_step(
        step, dt, lrm, mfu, progress, epoch_info=f"epoch: {epoch}", log_every=100
    )

    # ETA
    steps_done = step - 10
    if steps_done > 0:
        avg_time = trainer.total_training_time / steps_done
        remaining = num_iterations - step
        eta_str = f" | eta: {remaining * avg_time / 60:.1f}m"
    else:
        eta_str = ""
    if eta_str:
        print0(eta_str)

    if step % 100 == 0:
        wandb_run.log({"train/epoch": epoch})

    first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
    step += 1
    trainer.manage_gc(step, first_step_of_run=first_step_of_run)

# Final stats
trainer.summary()

from nanochat.report import get_report

get_report().log(
    section="Base model training",
    data=[
        user_config,
        {
            "Number of parameters": num_params,
            "Number of FLOPs per token": f"{num_flops_per_token:e}",
            "Calculated number of iterations": num_iterations,
            "Number of training tokens": total_tokens,
            "Tokens : Scaling params ratio": total_batch_size
            * num_iterations
            / num_scaling_params,
            "DDP world size": ddp_world_size,
            "warmup_steps": args.warmup_steps,
            "warmdown_ratio": args.warmdown_ratio,
            "final_lr_frac": args.final_lr_frac,
        },
        {
            "Minimum validation bpb": trainer.min_val_bpb
            if val_bpb is not None
            else None,
            "Final validation bpb": val_bpb,
            "CORE metric estimate": results.get("core_metric", None),
            "Total training time": f"{trainer.total_training_time / 60:.2f}m",
            "Peak memory usage": f"{get_max_memory() / 1024 / 1024:.2f}MiB",
        },
    ],
)

wandb_run.finish()
compute_cleanup()
