"""Experimental long-context alert head; never enabled by the production server.

The frozen CRNN supplies 40ms embeddings. Mean/max pooling keeps one token per
second; relative level contrasts provide gain-resistant prominence information.
The small causal GRU learns from these tokens, rather than counting old alerts.
"""
from collections import deque
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from torch import nn

FEATURE_DIM = 386  # 192 mean + 192 max + two relative level features
FEATURE_VERSION = 'meanmax-1s-local-median5-crest-v2'


class TemporalAlertHead(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, hidden_size=32):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_size = hidden_size
        self.register_buffer('mean', torch.zeros(feature_dim))
        self.register_buffer('scale', torch.ones(feature_dim))
        self.rnn = nn.GRU(feature_dim, hidden_size, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden_size, 16), nn.ReLU(),
                                 nn.Dropout(.1), nn.Linear(16, 1))
        self.impact = nn.Sequential(nn.Linear(feature_dim, 32), nn.ReLU(),
                                    nn.Dropout(.1), nn.Linear(32, 1))

    def fit_normalization(self, training_features):
        values = np.asarray(training_features, np.float32).reshape(-1, self.feature_dim)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('Expected finite, non-empty training features')
        self.mean.copy_(torch.from_numpy(values.mean(0)))
        self.scale.copy_(torch.from_numpy(np.maximum(values.std(0), 1e-3)))

    def forward(self, x):
        normalized = (x - self.mean) / self.scale
        h, _ = self.rnn(normalized)
        return self.out(h[:, -1]).squeeze(-1)

    def impact_logits(self, x):
        return self.impact((x - self.mean) / self.scale).squeeze(-1)


class SecondTokens:
    def __init__(self):
        self.levels = deque(maxlen=5)

    def reset(self):
        self.levels.clear()

    def extract(self, frame_features, pcm):
        frames = np.asarray(frame_features, np.float32)
        if frames.shape == (1, 250, 192):
            frames = frames[0]
        if frames.shape != (250, 192) or not np.isfinite(frames).all():
            raise ValueError('Expected finite [250,192] CRNN embeddings')
        wave = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        if len(wave) != 160000:
            raise ValueError('Expected exactly 10 seconds of mono PCM16')
        grouped = frames.reshape(10, 25, 192)
        pooled = np.concatenate([grouped.mean(1), grouped.max(1)], axis=1)
        seconds = wave.reshape(10, 16000)
        rms = 20 * np.log10(np.sqrt(np.mean(seconds ** 2, axis=1)) + 1e-8)
        peak = 20 * np.log10(np.max(np.abs(seconds), axis=1) + 1e-8)
        contrasts = []
        for level, top in zip(rms, peak):
            self.levels.append(float(level))
            reference = float(np.median(self.levels))
            contrasts.append([level - reference, top - level])
        return np.concatenate([pooled, np.asarray(contrasts, np.float32)], axis=1)


class TemporalAlertSession:
    """One wash, 90s feature buffer, updated after each completed 10s chunk.

    A score is experimental alert-needed evidence, not a calibrated probability
    of a fault or an automatic notification. Call reset() for a new wash or gap.
    """
    def __init__(self, detector, head, context_seconds=90):
        if context_seconds < 10 or context_seconds % 10:
            raise ValueError('Context must be a positive multiple of 10 seconds')
        self.detector = detector
        self.detector.net.eval()
        for parameter in self.detector.net.parameters():
            parameter.requires_grad_(False)
        self.head = head.eval()
        self.context_seconds = context_seconds
        self.features = deque(maxlen=context_seconds)
        self.extractor = SecondTokens()
        self.elapsed_seconds = 0

    def reset(self):
        self.features.clear()
        self.extractor.reset()
        self.elapsed_seconds = 0

    def push(self, pcm):
        frames = self.detector.frame_features(pcm).cpu().numpy()
        tokens = self.extractor.extract(frames, pcm)
        self.features.extend(tokens)
        self.elapsed_seconds += 10
        result = dict(end_s=self.elapsed_seconds, context_seconds=len(self.features),
                      calibrated=False, notification_sent=False)
        with torch.inference_mode():
            impact = float(torch.sigmoid(self.head.impact_logits(torch.from_numpy(tokens)[None])).max())
        result['impact_score'] = impact
        if len(self.features) < self.context_seconds:
            return dict(result, status='collecting', alert_score=None)
        x = torch.from_numpy(np.asarray(self.features, np.float32))[None]
        with torch.inference_mode():
            score = float(torch.sigmoid(self.head(x))[0])
        return dict(result, status='experimental_score', alert_score=score)

    @classmethod
    def load(cls, detector, assets):
        assets = Path(assets)
        config = json.loads((assets / 'temporal_config.json').read_text(encoding='utf8'))
        for name, field in [('best.pt', 'encoder_sha256'), ('norm.npz', 'encoder_norm_sha256')]:
            with (detector.assets / name).open('rb') as source:
                actual = hashlib.file_digest(source, 'sha256').hexdigest()
            if config.get(field) != actual:
                raise ValueError(f'Temporal head requires its matching CRNN {name}')
        if config['feature_dim'] != FEATURE_DIM:
            raise ValueError('The energy-only control is not a deployable CRNN temporal head')
        if config.get('feature_version') != FEATURE_VERSION:
            raise ValueError('Temporal feature definition differs from the trained checkpoint')
        head = TemporalAlertHead(config['feature_dim'], config['hidden_size'])
        head.load_state_dict(torch.load(assets / 'temporal_head.pt', map_location='cpu', weights_only=True))
        return cls(detector, head, config['context_seconds'])
