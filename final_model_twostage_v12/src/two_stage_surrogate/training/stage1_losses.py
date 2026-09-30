from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Stage1LossConfig:
    uv_weight: float = 1.0
    w_weight: float = 1.0
    theta_prime_weight: float = 1.0
    gradient_weight: float = 0.05
    predict_w: bool = True
    active_w_weight: float = 0.0
    active_w_threshold: float = 0.05
    active_w_boost: float = 4.0
    lowpass_kernel: int = 9
    low_weight: float = 0.2
    detail_weight: float = 0.12
    detail_w_weight: float = 0.02
    detail_gradient_weight: float = 0.06
    detail_correlation_weight: float = 0.02


# Average values over valid masked cells only.
def masked_mean(value: Tensor, mask: Tensor, eps: float = 1e-6) -> Tensor:
    mask = mask.to(dtype=value.dtype)
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(1)
    mask = mask.expand_as(value)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


# Compute masked mean-squared error.
def masked_mse(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    return masked_mean((pred - target).square(), mask)


# Compute L1 loss on field gradients.
def gradient_l1(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    loss = pred.new_tensor(0.0)
    terms = 0
    for dim in (-3, -2, -1):
        pred_grad = pred.diff(dim=dim)
        target_grad = target.diff(dim=dim)
        grad_mask = mask
        if dim == -3:
            grad_mask = mask[:, :, 1:, :, :] * mask[:, :, :-1, :, :]
        elif dim == -2:
            grad_mask = mask[:, :, :, 1:, :] * mask[:, :, :, :-1, :]
        elif dim == -1:
            grad_mask = mask[:, :, :, :, 1:] * mask[:, :, :, :, :-1]
        loss = loss + masked_mean((pred_grad - target_grad).abs(), grad_mask)
        terms += 1
    return loss / max(1, terms)


def masked_lowpass(value: Tensor, mask: Tensor, kernel: int) -> Tensor:
    if kernel <= 1:
        return value
    if kernel % 2 == 0:
        raise ValueError("lowpass_kernel must be odd")
    mask = mask.to(dtype=value.dtype)
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(1)
    mask = mask.expand_as(value)
    pad = kernel // 2
    window = (1, kernel, kernel)
    padding = (0, pad, pad)
    numerator = F.avg_pool3d(value * mask, kernel_size=window, stride=1, padding=padding)
    denominator = F.avg_pool3d(mask, kernel_size=window, stride=1, padding=padding).clamp_min(1e-6)
    return numerator / denominator


def masked_corr_loss(pred: Tensor, target: Tensor, mask: Tensor, eps: float = 1e-6) -> Tensor:
    mask = mask.to(dtype=pred.dtype)
    while mask.ndim < pred.ndim:
        mask = mask.unsqueeze(1)
    mask = mask.expand_as(pred)
    count = mask.sum().clamp_min(eps)
    pred_mean = (pred * mask).sum() / count
    target_mean = (target * mask).sum() / count
    pred_centered = (pred - pred_mean) * mask
    target_centered = (target - target_mean) * mask
    numerator = (pred_centered * target_centered).sum()
    denominator = (pred_centered.square().sum() * target_centered.square().sum()).sqrt().clamp_min(eps)
    return 1.0 - numerator / denominator


def detail_loss_terms(
    pred_full: Tensor,
    pred_low: Tensor | None,
    pred_detail: Tensor | None,
    target: Tensor,
    mask: Tensor,
    *,
    kernel: int,
) -> tuple[Tensor, Tensor, Tensor]:
    if pred_low is None or pred_detail is None:
        zero = pred_full.new_tensor(0.0)
        return zero, zero, zero
    target_low = masked_lowpass(target, mask, kernel)
    target_detail = target - target_low
    low_loss = masked_mse(pred_low, target_low, mask)
    detail_loss = masked_mse(pred_detail, target_detail, mask)
    detail_grad_loss = gradient_l1(pred_detail, target_detail, mask)
    return low_loss, detail_loss, detail_grad_loss


# Computes the Stage1Loss training objective.
class Stage1Loss(nn.Module):
    """Masked Stage 1 loss with separate output-family weights.

    Targets are expected to be independently normalized before this loss is
    called. That keeps u/v, w and theta-prime on comparable numerical scales.
    """

    # Store constructor arguments and initialize object state.
    def __init__(self, config: Stage1LossConfig | dict[str, Any]) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = Stage1LossConfig(**config)
        self.config = config

    # Run the forward pass for this module.
    def forward(self, pred: dict[str, Tensor], target: dict[str, Tensor], mask: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        uv_loss = masked_mse(pred["uv"], target["uv"], mask)
        use_w = self.config.predict_w and "w" in pred and "w" in target

        if use_w and self.config.active_w_weight > 0:
            active = (target["w"].abs() >= self.config.active_w_threshold).to(target["w"].dtype)
            w_mask = mask * (1.0 + self.config.active_w_boost * active)
            w_loss = masked_mean((pred["w"] - target["w"]).square(), w_mask)
        elif use_w:
            w_loss = masked_mse(pred["w"], target["w"], mask)
        else:
            w_loss = uv_loss.new_tensor(0.0)

        theta_loss = masked_mse(pred["theta_prime"], target["theta_prime"], mask)
        grad_terms = [
            gradient_l1(pred["uv"], target["uv"], mask),
            gradient_l1(pred["theta_prime"], target["theta_prime"], mask),
        ]
        if use_w:
            grad_terms.append(gradient_l1(pred["w"], target["w"], mask))
        grad_loss = sum(grad_terms) / max(1, len(grad_terms))

        low_losses = []
        detail_losses = []
        detail_grad_losses = []
        detail_corr_losses = []
        uv_low, uv_detail, uv_detail_grad = detail_loss_terms(
            pred["uv"],
            pred.get("uv_low"),
            pred.get("uv_detail"),
            target["uv"],
            mask,
            kernel=self.config.lowpass_kernel,
        )
        theta_low, theta_detail, theta_detail_grad = detail_loss_terms(
            pred["theta_prime"],
            pred.get("theta_prime_low"),
            pred.get("theta_prime_detail"),
            target["theta_prime"],
            mask,
            kernel=self.config.lowpass_kernel,
        )
        low_losses.extend([uv_low, theta_low])
        detail_losses.extend([uv_detail, theta_detail])
        detail_grad_losses.extend([uv_detail_grad, theta_detail_grad])
        if "uv_detail" in pred:
            uv_target_detail = target["uv"] - masked_lowpass(target["uv"], mask, self.config.lowpass_kernel)
            detail_corr_losses.append(masked_corr_loss(pred["uv_detail"], uv_target_detail, mask))
        if "theta_prime_detail" in pred:
            theta_target_detail = target["theta_prime"] - masked_lowpass(target["theta_prime"], mask, self.config.lowpass_kernel)
            detail_corr_losses.append(masked_corr_loss(pred["theta_prime_detail"], theta_target_detail, mask))
        w_detail_loss = uv_loss.new_tensor(0.0)
        if use_w:
            w_low, w_detail, w_detail_grad = detail_loss_terms(
                pred["w"],
                pred.get("w_low"),
                pred.get("w_detail"),
                target["w"],
                mask,
                kernel=self.config.lowpass_kernel,
            )
            low_losses.append(w_low)
            w_detail_loss = w_detail + self.config.detail_gradient_weight * w_detail_grad

        low_loss = sum(low_losses) / max(1, len(low_losses))
        detail_loss = sum(detail_losses) / max(1, len(detail_losses))
        detail_grad_loss = sum(detail_grad_losses) / max(1, len(detail_grad_losses))
        detail_corr_loss = (
            sum(detail_corr_losses) / max(1, len(detail_corr_losses))
            if detail_corr_losses
            else uv_loss.new_tensor(0.0)
        )

        total = (
            self.config.uv_weight * uv_loss
            + self.config.theta_prime_weight * theta_loss
            + self.config.gradient_weight * grad_loss
            + self.config.low_weight * low_loss
            + self.config.detail_weight * detail_loss
            + self.config.detail_gradient_weight * detail_grad_loss
            + self.config.detail_correlation_weight * detail_corr_loss
        )
        if use_w:
            total = total + self.config.w_weight * w_loss + self.config.detail_w_weight * w_detail_loss
        parts = {
            "loss": total.detach(),
            "uv": uv_loss.detach(),
            "theta_prime": theta_loss.detach(),
            "gradient": grad_loss.detach(),
            "low": low_loss.detach(),
            "detail": detail_loss.detach(),
            "detail_gradient": detail_grad_loss.detach(),
            "detail_correlation": detail_corr_loss.detach(),
        }
        if use_w:
            parts["w"] = w_loss.detach()
            parts["w_detail"] = w_detail_loss.detach()
        return total, parts
