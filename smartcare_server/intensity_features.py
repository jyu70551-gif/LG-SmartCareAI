"""Aligned mel-power strength features; not sound-pressure-level measurements."""
import math
import torch

INTENSITY_VERSION = 'mel-power-level-relative-attack-v1'
INTENSITY_NAMES = ['mel_power_db_over_80', 'clip_median_contrast_db_over_20',
                   'positive_frame_rise_db_over_20']


def intensity_features(normalized_logmel, mu, sd):
    """[B,64,500] -> [B,250,3], aligned to the existing CRNN's 40ms steps.

    Undo the fixed training normalization before summing mel power. Overlapping
    mel filters make this a spectral energy proxy, not waveform RMS/dBFS/SPL.
    The baseline is the median of this entire 10-second input, not a separated
    background estimate; sustained events can change it. Inference already uses
    the whole 10s clip (bidirectional GRU), so no extra future clip is required.
    """
    x = normalized_logmel
    if x.ndim != 3 or x.shape[1:] != (64, 500) or not torch.isfinite(x).all():
        raise ValueError('Expected finite normalized log-mel [batch,64,500]')
    mu = torch.as_tensor(mu, dtype=x.dtype, device=x.device).reshape(1, 64, 1)
    sd = torch.as_tensor(sd, dtype=x.dtype, device=x.device).reshape(1, 64, 1)
    if not torch.isfinite(mu).all() or not torch.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError('Expected finite normalization statistics with positive sd')
    log_power = x * sd + mu
    level = torch.logsumexp(log_power, dim=1) * (10 / math.log(10))
    level = level.reshape(len(x), 250, 2).mean(-1)
    contrast = level - level.median(dim=1, keepdim=True).values
    rise = torch.cat([torch.zeros_like(level[:, :1]), (level[:, 1:] - level[:, :-1]).clamp_min(0)], dim=1)
    return torch.stack([level / 80, contrast / 20, rise / 20], dim=-1)
