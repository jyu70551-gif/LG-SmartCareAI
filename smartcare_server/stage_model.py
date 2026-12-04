"""Log-mel CNNs shared by offline training and streaming stage inference."""
import numpy as np
import torch
from torch import nn
import torchaudio

STAGES = ['inlet', 'wash', 'soak', 'spin']
STAGE_NAMES = ['급수', '세탁', '불림', '탈수']
FEATURE_CONFIG = {'sample_rate': 16000, 'n_fft': 1024, 'hop_length': 320,
                  'n_mels': 64, 'f_min': 20, 'f_max': 8000, 'log_eps': 1e-6, 'time_pool': 2}

def mel_transform():
    return torchaudio.transforms.MelSpectrogram(16000, n_fft=1024, hop_length=320,
                                               n_mels=64, f_min=20, f_max=8000)

def logmel(wave, transform):
    if len(wave) != 160000: raise ValueError('Expected ten seconds at 16kHz')
    with torch.inference_mode():
        values = torch.log(transform(torch.from_numpy(np.asarray(wave, dtype=np.float32))) + 1e-6)[:, :500]
        return values.reshape(64, 250, 2).mean(-1).numpy().astype(np.float16)

def normalize(x):
    return (x - x.mean(dim=(-1, -2), keepdim=True)) / x.std(dim=(-1, -2), keepdim=True, correction=0).clamp_min(1e-5)

class StageCNN(nn.Module):
    def __init__(self, architecture='improved'):
        super().__init__()
        self.architecture = architecture
        layers = []
        for ci, co in [(1, 8), (8, 16), (16, 32), (32, 64)]:
            layers += [nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        if architecture == 'baseline':
            self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(64, 4))
        elif architecture == 'improved':
            # Preserve four frequency regions and temporal variation, instead of discarding both axes.
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(.3), nn.Linear(512, 96),
                                      nn.ReLU(), nn.Dropout(.2), nn.Linear(96, 4))
        else: raise ValueError('Unknown architecture')

    def forward(self, x):
        h = self.features(normalize(x))
        if self.architecture == 'baseline': return self.head(h.mean((-1, -2)))
        stats = torch.cat([h.mean(-1), h.std(-1, correction=0)], dim=1)
        return self.head(stats)
