"""Ten-second phase classifier. Scores are calibrated model probabilities, not guarantees."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from stage_model import FEATURE_CONFIG, STAGES, StageCNN, logmel, mel_transform


class StageDetector:
    def __init__(self, folder):
        folder = Path(folder)
        self.config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        if self.config['feature_config'] != FEATURE_CONFIG or self.config['classes'] != STAGES:
            raise ValueError('Incompatible phase model preprocessing or class order')
        weights = folder / 'best.pt'
        if hashlib.sha256(weights.read_bytes()).hexdigest() != self.config['weights_sha256']:
            raise ValueError('Phase model checksum mismatch')
        if not 0 < self.config['temperature'] or not 0 <= self.config['threshold'] <= 1:
            raise ValueError('Invalid phase calibration')
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        if checkpoint['architecture'] != self.config['architecture']:
            raise ValueError('Incompatible phase model architecture')
        self.net = StageCNN(self.config['architecture'])
        self.net.load_state_dict(checkpoint['net'])
        self.net.eval()
        self.transform = mel_transform()
        self.version = self.config['version']

    def detect(self, pcm):
        if len(pcm) != 320000:
            raise ValueError('Phase model requires ten seconds of mono PCM16 at 16kHz')
        wave = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.
        result = dict(stage_estimate='unknown', stage_source='model',
                      stage_confidence=None, stage_model_version=self.version)
        # Four-phase training has no silence/end class. Do not guess a phase for digital silence.
        if not np.any(wave):
            return result
        features = torch.from_numpy(logmel(wave, self.transform).astype(np.float32))[None, None]
        with torch.inference_mode():
            probabilities = torch.softmax(self.net(features)[0] / self.config['temperature'], 0)
        score, index = probabilities.max(0)
        result['stage_confidence'] = float(score)
        if float(score) >= self.config['threshold']:
            result['stage_estimate'] = STAGES[int(index)]
        return result


def phase_context(context, prediction):
    """Preserve explicit device/customer/test context and all capture conditions."""
    if prediction is None or context.get('stage_source', 'unknown') in {'device', 'customer', 'test_metadata'}:
        return dict(context)
    return {**context, **prediction}
