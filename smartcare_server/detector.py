"""Inference architecture and feature extraction matching archived CRNN v3 FA."""
import json
from pathlib import Path
import numpy as np

CLASSES = ['inlet_hiss', 'unbalance_knock', 'rattle_buzz', 'coin_hits',
           'snag_squeal', 'bearing_wear', 'door_lock', 'door_unlock', 'gear_click']
NORMAL = {'door_lock', 'door_unlock', 'gear_click'}

class Detector:
    def __init__(self, assets=Path(__file__).parent / 'assets'):
        import torch
        import torch.nn as nn
        import torchaudio
        self.torch = torch
        self.assets = Path(assets)
        torch.set_num_threads(2)

        class CRNN(nn.Module):
            def __init__(self):
                super().__init__()
                def blk(ci, co):
                    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1),
                        nn.BatchNorm2d(co), nn.ReLU(), nn.MaxPool2d((2, 1)), nn.Dropout(.1))
                self.cnn = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), blk(64, 64))
                self.rnn = nn.GRU(256, 96, batch_first=True, bidirectional=True)
                self.out = nn.Linear(192, 9)
            def encode_frames(self, x):
                x = .5 * (x[..., 0::2] + x[..., 1::2])
                h = self.cnn(x.unsqueeze(1)).flatten(1, 2).transpose(1, 2)
                return self.rnn(h)[0]
            def forward(self, x):
                return self.out(self.encode_frames(x))

        self.net = CRNN()
        self.net.load_state_dict(torch.load(assets / 'best.pt', map_location='cpu', weights_only=True))
        self.net.eval()
        norm = np.load(assets / 'norm.npz')
        self.mu, self.sd = norm['mu'][:, None], norm['sd'][:, None]
        self.config = json.loads((assets / 'postproc.json').read_text())
        self.mel = torchaudio.transforms.MelSpectrogram(
            16000, n_fft=1024, hop_length=320, n_mels=64, f_min=20, f_max=8000)

    def input_features(self, pcm):
        """The unchanged normalized 10s log-mel input, shared by both heads."""
        torch = self.torch
        y = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        if len(y) != 160000: raise ValueError('Expected exactly 10 seconds of 16kHz mono PCM16')
        with torch.inference_mode():
            x = torch.log(self.mel(torch.from_numpy(y)) + 1e-8)[:, :500].numpy()
            return torch.from_numpy(((x - self.mu) / self.sd).astype(np.float32))[None]

    def frame_features(self, pcm):
        """Frozen-encoder features before the original nine-class output: [1,250,192]."""
        with self.torch.inference_mode():
            return self.net.encode_frames(self.input_features(pcm))

    def detect(self, pcm):
        return self.analyze(pcm)[0]

    def analyze(self, pcm):
        """Events plus the per-frame probabilities [250, 9] used by the wash-level alert policy."""
        torch = self.torch
        with torch.inference_mode():
            probs = torch.sigmoid(self.net(self.input_features(pcm)))[0].numpy()
        return self.events_from_probabilities(probs), probs

    def events_from_probabilities(self, probs):
        """Shared, unchanged class thresholds and median filtering for all heads."""
        from scipy.ndimage import median_filter
        if probs.ndim != 2 or probs.shape[1] != len(CLASSES) or not np.isfinite(probs).all():
            raise ValueError('Expected finite per-frame probabilities for nine classes')
        events = []
        for k, label in enumerate(CLASSES):
            cfg = self.config[label]
            active = median_filter((probs[:, k] >= cfg['thr']).astype(np.uint8), size=cfg['med'], mode='constant')
            edges = np.diff(np.r_[0, active, 0].astype(int))
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                events.append(dict(label=label, onset=round(a*.04, 2), offset=round(b*.04, 2),
                                   score=round(float(probs[a:b, k].max()), 4), normal=label in NORMAL))
        return events
