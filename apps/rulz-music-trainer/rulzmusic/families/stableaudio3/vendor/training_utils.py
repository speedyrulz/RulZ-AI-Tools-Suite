"""Training helpers copied from stable_audio_3/training/utils.py (resize_padding_mask,
create_augmented_padding_mask, compute_normalized_mse, compute_masked_loss); the rest of that module
imports PyTorch Lightning and wandb and is not vendored."""
import math
import typing as tp

import torch


def resize_padding_mask(padding_mask: torch.Tensor, target_length: int) -> torch.Tensor:
    """Resize a padding mask to target_length using ceiling-based length scaling.

    Unlike F.interpolate(mode="nearest"), this ensures any target position
    that partially overlaps valid audio is marked valid (rounds up).

    Args:
        padding_mask: (B, T) or (T,) tensor where 1/True = valid, 0/False = padding
        target_length: desired output length
    Returns:
        Resized boolean mask with same ndim as input
    """
    if padding_mask.ndim == 1:
        valid_length = padding_mask.sum()
        source_length = padding_mask.shape[0]
        valid_target_length = torch.ceil(
            valid_length.float() * target_length / source_length
        ).long().clamp(max=target_length)
        positions = torch.arange(target_length, device=padding_mask.device)
        return positions < valid_target_length
    else:
        valid_lengths = padding_mask.sum(dim=-1)  # (B,)
        source_length = padding_mask.shape[-1]
        valid_target_lengths = torch.ceil(
            valid_lengths.float() * target_length / source_length
        ).long().clamp(max=target_length)
        positions = torch.arange(target_length, device=padding_mask.device).unsqueeze(0)
        return positions < valid_target_lengths.unsqueeze(1)


def create_augmented_padding_mask(
    padding_mask: torch.Tensor,
    silence_extension_scale_seconds: float = 0.0,
    sample_rate: int = 44100,
    downsampling_ratio: int = 1,
) -> torch.Tensor:
    """
    Augment padding mask by randomly extending the valid region to include silence.

    This helps the model learn to handle silence at the end of audio by randomly
    including some of the padded (silent) region as valid.

    Uses an exponential distribution so most extensions are small (within ~scale seconds)
    but can occasionally extend to the full sequence length.

    Args:
        padding_mask: Boolean tensor of shape (batch, seq_len) where True = valid audio
        silence_extension_scale_seconds: Scale (mean) of exponential distribution in seconds.
            ~63% of samples within 1x scale, ~86% within 2x, ~95% within 3x.
        sample_rate: Audio sample rate (used to convert seconds to tokens)
        downsampling_ratio: Downsampling ratio from pretransform (to convert samples to latent tokens)

    Returns:
        Augmented padding mask of shape (batch, seq_len) where True = valid region (audio + extended silence)
    """
    if silence_extension_scale_seconds <= 0:
        return padding_mask

    batch_size, seq_len = padding_mask.shape
    device = padding_mask.device

    # Find the last valid position for each batch element
    valid_lengths = padding_mask.sum(dim=-1)  # (batch,)

    # Calculate scale in tokens for exponential distribution
    scale_tokens = silence_extension_scale_seconds * sample_rate / downsampling_ratio

    # Sample from exponential distribution (biased toward smaller values)
    # Exponential: ~63% within 1x scale, ~86% within 2x, ~95% within 3x
    random_extensions = torch.empty(batch_size, device=device).exponential_(lambd=1.0/scale_tokens)
    random_extensions = random_extensions.long()

    # Extend valid lengths, clamping to sequence length (allows extension to full padding)
    augmented_lengths = torch.clamp(valid_lengths + random_extensions, max=seq_len)

    # Create augmented mask: True where position < augmented_length
    positions = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, seq_len)
    augmented_mask = positions < augmented_lengths.unsqueeze(1)  # (batch, seq_len)

    return augmented_mask


def compute_normalized_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_mask: torch.Tensor,
    loss_normalization: str = "none",
    loss_norm_eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute MSE normalized by detached target magnitude.

    Prevents high-magnitude latents from dominating the loss,
    ensuring quiet passages receive equal learning signal.

    Normalization is only applied to valid (non-padded) regions.
    Padded regions retain raw MSE for compatibility with mask_loss_weight.

    Args:
        pred: [B, C, T] predicted tensor
        target: [B, C, T] target tensor
        loss_mask: [B, T] boolean, True = valid (non-padded), or None
        loss_normalization: One of "none", "timestep", "sample", "sample_channel"
        loss_norm_eps: Epsilon for numerical stability

    Returns:
        Per-element MSE [B, C, T], normalized for signal, raw for padding
    """
    mse = (pred - target) ** 2  # [B, C, T]

    if loss_normalization == "none":
        return mse

    if loss_mask is None:
        mask_expanded = torch.ones(pred.shape[0], 1, pred.shape[2], device=pred.device, dtype=torch.bool)
    else:
        mask_expanded = loss_mask.unsqueeze(1)  # [B, 1, T]

    with torch.no_grad():
        if loss_normalization == "timestep":
            # Var across channels at each timestep [B, 1, T]
            mag_sq = torch.mean((target - torch.mean(target, dim=1, keepdim=True)) ** 2, dim=1, keepdim=True) + loss_norm_eps
        else:
            # For sample/sample_channel modes, exclude padding via NaN masking
            masked_targets = torch.where(mask_expanded, target, float('nan'))

            if loss_normalization == "sample":
                sample_mean = torch.nanmean(masked_targets, dim=(1, 2), keepdim=True)
                mag_sq = torch.nanmean((masked_targets - sample_mean) ** 2, dim=(1, 2), keepdim=True) + loss_norm_eps
            elif loss_normalization == "sample_channel":
                channel_mean = torch.nanmean(masked_targets, dim=2, keepdim=True)
                mag_sq = torch.nanmean((masked_targets - channel_mean) ** 2, dim=2, keepdim=True) + loss_norm_eps
            else:
                raise ValueError(f"Unknown loss normalization mode: {loss_normalization}")

            # Handle edge case where entire sample is padding (all NaN -> NaN variance)
            mag_sq = torch.where(torch.isnan(mag_sq), torch.ones_like(mag_sq), mag_sq)

    # Only normalize signal regions; keep padding MSE raw for mask_loss_weight compatibility
    normalized_mse = mse / mag_sq
    return torch.where(mask_expanded, normalized_mse, mse)


def compute_masked_loss(
    loss_full: torch.Tensor,
    loss_mask: torch.Tensor,
    mask_padding_attention: bool,
    mask_loss_weight: float = 0.0,
) -> tuple:
    """
    Compute loss with separate signal and padding contributions.

    Args:
        loss_full: Full loss tensor of shape (B, C, T)
        loss_mask: Boolean mask of shape (B, T) where True = signal, False = padding
        mask_padding_attention: If True, only compute loss on signal region
        mask_loss_weight: Weight for padding loss when mask_padding_attention is False

    Returns:
        Tuple of (loss, signal_mean, padding_mean) where:
            - loss: The final scalar loss
            - signal_mean: Mean loss on signal region (for logging)
            - padding_mean: Mean loss on padding region (for logging)
    """
    # Compute separate signal and padding losses
    signal = torch.where(loss_mask.unsqueeze(1), loss_full, 0.0)
    signal_sum = signal.sum(dim=(1, 2))
    n_channels = loss_full.shape[1]
    signal_count = loss_mask.sum(dim=1) * n_channels

    padding = torch.where(~loss_mask.unsqueeze(1), loss_full, 0.0)
    padding_sum = padding.sum(dim=(1, 2))
    padding_count = (~loss_mask).sum(dim=1) * n_channels

    if mask_padding_attention:
        # When attention masking is on, only compute loss on signal region
        # (padding saw no attention, so loss there is meaningless)
        per_sample_loss = signal_sum / (signal_count + 1e-8)
        loss = per_sample_loss.mean()
    else:
        # Weighted loss: signal + mask_loss_weight * padding
        w = mask_loss_weight
        denom = signal_count + w * padding_count + 1e-8
        per_sample_loss = (signal_sum + w * padding_sum) / denom
        loss = per_sample_loss.mean()

    # Compute separate means for logging
    signal_mean = signal.sum() / (signal_count.sum() + 1e-8)
    padding_mean = padding.sum() / (padding_count.sum() + 1e-8)

    return loss, signal_mean.detach(), padding_mean.detach()
