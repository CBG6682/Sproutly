from __future__ import annotations

import inspect
import math
import os
from pathlib import Path
import shutil
from typing import Any, Mapping

import torch
from torch import nn
from torch.utils.data import DataLoader

from Sproutly.Core.hardware import resolve_amp_dtype
from Sproutly.Core.schemas import AdaptConfig
from Sproutly.Utils.repro import get_rng_state, seed_everything, set_rng_state


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear-warmup + cosine-decay LR scheduler."""
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _move_batch_to_device(
    batch: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Move tensor entries in a batch dictionary onto the target device."""
    moved: dict[str, Any] = {}
    non_blocking = device.type == "cuda"
    for key, val in batch.items():
        if isinstance(val, torch.Tensor):
            moved[key] = val.to(device=device, non_blocking=non_blocking)
        else:
            moved[key] = val
    return moved


def _forward_wrapper(
    wrapper: nn.Module,
    batch: Mapping[str, Any],
    progress: float,
    accepts_progress: bool,
) -> torch.Tensor:
    """Dispatch vision or text batch fields into wrapper.forward and return scalar loss."""
    if "pixel_values" in batch:
        kwargs: dict[str, Any] = {"pixel_values": batch["pixel_values"]}
        if accepts_progress:
            kwargs["progress"] = progress
        outputs = wrapper(**kwargs)
    elif "input_ids" in batch:
        kwargs = {"input_ids": batch["input_ids"]}
        if "attention_mask" in batch and batch["attention_mask"] is not None:
            kwargs["attention_mask"] = batch["attention_mask"]
        else:
            kwargs["attention_mask"] = torch.ones_like(batch["input_ids"], dtype=torch.long)
        for opt_key in ("labels", "noisy_input_ids", "noisy_attention_mask"):
            if opt_key in batch and batch[opt_key] is not None:
                kwargs[opt_key] = batch[opt_key]
        outputs = wrapper(**kwargs)
    else:
        raise ValueError(
            f"Unsupported batch keys {list(batch.keys())}; expected 'pixel_values' or 'input_ids'."
        )

    if isinstance(outputs, Mapping):
        if "loss" not in outputs:
            raise KeyError("Wrapper forward output dict must contain a 'loss' key.")
        loss = outputs["loss"]
    elif isinstance(outputs, torch.Tensor):
        loss = outputs
    else:
        raise TypeError(f"Unsupported wrapper forward return type: {type(outputs).__name__}.")

    return loss.float()


class LoRAAdaptTrainer:
    """Mixed-precision LoRA domain adaptation trainer with full checkpoint resume."""

    @staticmethod
    def save_checkpoint(
        path: str | Path,
        wrapper: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler | None,
        *,
        epoch: int,
        next_epoch: int,
        next_batch_idx: int,
        step: int,
        history: dict[str, list[float]],
        amp_dtype: str,
        trainable_only: bool = False,
    ) -> Path:
        """Persist model (full or trainable-only), optimizer, scheduler, scaler, progress, and RNG state."""
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        full_state = wrapper.state_dict()
        if trainable_only:
            trainable_names = {
                name for name, param in wrapper.named_parameters() if param.requires_grad
            }
            if trainable_names:
                model_state = {k: v for k, v in full_state.items() if k in trainable_names}
                saved_trainable_only = True
            else:
                model_state = full_state
                saved_trainable_only = False
        else:
            model_state = full_state
            saved_trainable_only = False

        payload = {
            "model": model_state,
            "trainable_only": saved_trainable_only,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": int(epoch),
            "next_epoch": int(next_epoch),
            "next_batch_idx": int(next_batch_idx),
            "step": int(step),
            "rng_state": get_rng_state(),
            "history": history,
            "amp_dtype": amp_dtype,
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    @staticmethod
    def load_checkpoint(
        path: str | Path,
        wrapper: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        scaler: torch.amp.GradScaler | None = None,
        device: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        """Restore training states from a full or trainable-only checkpoint onto target device."""
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        _ = torch.device(device)
        # Load tensors onto CPU so AdamW optimizer state["step"] remains on CPU on CUDA resume.
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        is_trainable_only = bool(payload.get("trainable_only", False))
        if is_trainable_only:
            incompatible = wrapper.load_state_dict(payload["model"], strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Unexpected keys in trainable checkpoint: {incompatible.unexpected_keys}"
                )
            trainable_names = {
                name for name, param in wrapper.named_parameters() if param.requires_grad
            }
            missing_trainable = [k for k in incompatible.missing_keys if k in trainable_names]
            if missing_trainable:
                raise RuntimeError(
                    f"Missing trainable parameters in checkpoint: {missing_trainable}"
                )
        else:
            wrapper.load_state_dict(payload["model"], strict=True)

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and "scheduler" in payload:
            scheduler.load_state_dict(payload["scheduler"])
        if scaler is not None and payload.get("scaler"):
            scaler.load_state_dict(payload["scaler"])
        if restore_rng and "rng_state" in payload:
            set_rng_state(payload["rng_state"])

        return payload

    def train(
        self,
        wrapper: nn.Module,
        dataloader: DataLoader,
        adapt_cfg: AdaptConfig,
        device: str = "cpu",
        amp_dtype: str = "auto",
        checkpoint_dir: Path | str | None = None,
        resume_from: Path | str | None = None,
        smoke_test: bool = False,
    ) -> dict[str, Any]:
        """Run domain adaptation training loop and return metrics/checkpoint metadata."""
        torch_device = torch.device(device)
        effective_amp = adapt_cfg.training.amp_dtype if amp_dtype == "auto" else amp_dtype
        resolved_amp = resolve_amp_dtype(effective_amp, torch_device.type)
        use_amp = resolved_amp is not None and torch_device.type == "cuda"
        use_scaler = use_amp and resolved_amp == torch.float16

        if resume_from is None:
            seed_everything(adapt_cfg.training.seed)

        wrapper.to(torch_device)
        trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable parameters found in adaptation wrapper.")

        num_batches = len(dataloader)
        if num_batches == 0:
            raise ValueError("Adaptation dataloader is empty.")

        max_epochs = 1 if smoke_test else max(1, adapt_cfg.training.epochs)
        max_batches_per_epoch = min(2, num_batches) if smoke_test else num_batches
        grad_accum = max(1, adapt_cfg.training.grad_accum_steps)
        steps_per_epoch = max(1, math.ceil(max_batches_per_epoch / grad_accum))
        total_steps = max(1, max_epochs * steps_per_epoch)
        warmup_steps = int(round(total_steps * adapt_cfg.training.warmup_ratio))

        base_lr = float(adapt_cfg.training.lr)
        lr_scale = float(getattr(adapt_cfg.training, "backbone_lr_scale", 1.0))
        backbone_mod = getattr(wrapper, "backbone", None)

        if lr_scale != 1.0 and backbone_mod is not None and hasattr(backbone_mod, "parameters"):
            backbone_param_ids = {
                id(p) for p in backbone_mod.parameters() if p.requires_grad
            }
            backbone_params = [
                p for p in trainable_params if id(p) in backbone_param_ids
            ]
            head_params = [
                p for p in trainable_params if id(p) not in backbone_param_ids
            ]
            param_groups: list[dict[str, Any]] = []
            if head_params:
                param_groups.append({"params": head_params, "lr": base_lr})
            if backbone_params:
                param_groups.append(
                    {"params": backbone_params, "lr": base_lr * lr_scale}
                )
            optimizer_params: Any = param_groups if param_groups else trainable_params
        else:
            optimizer_params = trainable_params

        optimizer = torch.optim.AdamW(
            optimizer_params,
            lr=base_lr,
            weight_decay=adapt_cfg.training.weight_decay,
        )
        scheduler = _build_cosine_warmup_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

        history: dict[str, list[float]] = {
            "train_loss": [],
            "step_losses": [],
            "grad_norms": [],
            "lrs": [],
        }
        start_epoch = 0
        start_batch_idx = 0
        global_step = 0
        last_ckpt_path: Path | None = None

        if resume_from is not None:
            payload = self.load_checkpoint(
                resume_from,
                wrapper=wrapper,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=torch_device,
                restore_rng=True,
            )
            start_epoch = int(payload.get("next_epoch", int(payload.get("epoch", 0)) + 1))
            start_batch_idx = int(payload.get("next_batch_idx", 0))
            global_step = int(payload.get("step", 0))
            loaded_hist = payload.get("history")
            if isinstance(loaded_hist, dict):
                for k in history:
                    if k in loaded_hist:
                        history[k] = [float(v) for v in loaded_hist[k]]

        forward_params = inspect.signature(wrapper.forward).parameters
        accepts_progress = "progress" in forward_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in forward_params.values()
        )

        wrapper.train()
        total_batches_all = max(1, max_epochs * max_batches_per_epoch)

        for epoch in range(start_epoch, max_epochs):
            optimizer.zero_grad(set_to_none=True)
            epoch_loss_acc: torch.Tensor | None = None
            epoch_batches = 0
            window_loss_acc: torch.Tensor | None = None
            window_batches = 0

            for batch_idx, raw_batch in enumerate(dataloader):
                if batch_idx >= max_batches_per_epoch:
                    break
                if epoch == start_epoch and batch_idx < start_batch_idx:
                    continue

                batch = _move_batch_to_device(raw_batch, torch_device)
                global_batch_idx = epoch * max_batches_per_epoch + batch_idx
                progress = (
                    float(global_batch_idx) / float(max(1, total_batches_all - 1))
                    if total_batches_all > 1
                    else 1.0
                )

                window_start = (batch_idx // grad_accum) * grad_accum
                window_size = min(grad_accum, max_batches_per_epoch - window_start)

                autocast_dtype = resolved_amp if use_amp else torch.float32
                with torch.amp.autocast(
                    device_type=torch_device.type,
                    dtype=autocast_dtype,
                    enabled=use_amp,
                ):
                    loss = _forward_wrapper(wrapper, batch, progress, accepts_progress)

                scaled_loss = loss / float(window_size)
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                loss_detached = loss.detach()
                epoch_loss_acc = (
                    loss_detached if epoch_loss_acc is None else epoch_loss_acc + loss_detached
                )
                epoch_batches += 1
                window_loss_acc = (
                    loss_detached if window_loss_acc is None else window_loss_acc + loss_detached
                )
                window_batches += 1

                is_step_boundary = ((batch_idx + 1) % grad_accum == 0) or (
                    batch_idx + 1 == max_batches_per_epoch
                )
                if is_step_boundary:
                    window_loss_val = float(
                        (window_loss_acc / float(max(1, window_batches))).item()
                    )
                    if not math.isfinite(window_loss_val):
                        raise FloatingPointError(
                            f"Non-finite adaptation loss detected at epoch={epoch}, batch={batch_idx}: {window_loss_val}."
                        )

                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            trainable_params,
                            adapt_cfg.training.max_grad_norm,
                        )
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        scale_after = scaler.get_scale()
                        optimizer.zero_grad(set_to_none=True)
                        step_applied = scale_after >= scale_before
                    else:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            trainable_params,
                            adapt_cfg.training.max_grad_norm,
                        )
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        step_applied = True

                    if step_applied:
                        scheduler.step()
                        global_step += 1

                    history["step_losses"].append(window_loss_val)
                    history["grad_norms"].append(float(grad_norm.detach().item()))
                    history["lrs"].append(float(optimizer.param_groups[0]["lr"]))
                    window_loss_acc = None
                    window_batches = 0

            if epoch_batches > 0 and epoch_loss_acc is not None:
                epoch_loss_val = float((epoch_loss_acc / float(epoch_batches)).item())
                if not math.isfinite(epoch_loss_val):
                    raise FloatingPointError(
                        f"Non-finite adaptation epoch loss detected at epoch={epoch}: {epoch_loss_val}."
                    )
                history["train_loss"].append(epoch_loss_val)

            if checkpoint_dir is not None:
                ckpt_dir = Path(checkpoint_dir)
                epoch_ckpt_path = self.save_checkpoint(
                    ckpt_dir / f"checkpoint_epoch_{epoch}.pt",
                    wrapper=wrapper,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    next_epoch=epoch + 1,
                    next_batch_idx=0,
                    step=global_step,
                    history=history,
                    amp_dtype=effective_amp,
                    trainable_only=True,
                )
                last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
                tmp_last_path = ckpt_dir / "last_checkpoint.pt.tmp"
                shutil.copy2(epoch_ckpt_path, tmp_last_path)
                os.replace(tmp_last_path, last_ckpt_path)

            # Reset start_batch_idx after resuming the first partial epoch
            start_batch_idx = 0

        final_loss = (
            history["train_loss"][-1]
            if history["train_loss"]
            else (history["step_losses"][-1] if history["step_losses"] else 0.0)
        )
        return {
            "train_loss": history["train_loss"],
            "step_losses": history["step_losses"],
            "grad_norms": history["grad_norms"],
            "lrs": history["lrs"],
            "final_loss": float(final_loss),
            "epochs_completed": len(history["train_loss"]),
            "steps_completed": global_step,
            "checkpoint_path": str(last_ckpt_path) if last_ckpt_path is not None else None,
        }
