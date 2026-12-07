import unittest
from unittest.mock import Mock
import numpy as np
import torch
from torch import nn
from detector import Detector
from temporal_alert import SecondTokens, TemporalAlertHead, TemporalAlertSession


class TemporalAlertTests(unittest.TestCase):
    def test_existing_classifier_is_bitwise_unchanged(self):
        detector = Detector()
        x = torch.randn(2, 64, 500)
        with torch.inference_mode():
            paired = .5 * (x[..., 0::2] + x[..., 1::2])
            h = detector.net.cnn(paired.unsqueeze(1)).flatten(1, 2).transpose(1, 2)
            legacy = detector.net.out(detector.net.rnn(h)[0])
            self.assertTrue(torch.equal(legacy, detector.net(x)))

    def test_pooling_preserves_short_peak_and_relative_levels_ignore_gain(self):
        frames = np.zeros((250, 192), np.float32)
        frames[5, 0] = 10
        wave = np.tile(np.arange(16000, dtype=np.int16) % 1000, 10)
        a = SecondTokens().extract(frames, wave.astype('<i2').tobytes())
        b = SecondTokens().extract(frames, (wave//2).astype('<i2').tobytes())
        self.assertEqual(a.shape, (10, 386))
        self.assertAlmostEqual(a[0, 0], .4)
        self.assertEqual(a[0, 192], 10)
        np.testing.assert_allclose(a[:, -2:], b[:, -2:], atol=.03)

    def test_warmup_sliding_buffer_and_reset_are_per_wash(self):
        detector = Mock()
        detector.net = nn.Linear(1, 1)
        detector.frame_features.return_value = torch.zeros(1, 250, 192)
        session = TemporalAlertSession(detector, TemporalAlertHead())
        pcm = bytes(320000)
        for _ in range(8):
            self.assertEqual(session.push(pcm)['status'], 'collecting')
        result = session.push(pcm)
        self.assertEqual(result['status'], 'experimental_score')
        self.assertEqual(result['context_seconds'], 90)
        self.assertFalse(result['notification_sent'])
        self.assertFalse(result['calibrated'])
        self.assertEqual(session.push(pcm)['end_s'], 100)
        self.assertEqual(len(session.features), 90)
        session.reset()
        self.assertEqual(session.push(pcm)['context_seconds'], 10)
        self.assertFalse(any(p.requires_grad for p in detector.net.parameters()))

    def test_normalization_uses_supplied_training_features_and_rejects_nan(self):
        head = TemporalAlertHead()
        head.fit_normalization(np.ones((2, 90, 386), np.float32)*3)
        self.assertTrue(torch.all(head.mean == 3))
        with self.assertRaises(ValueError):
            head.fit_normalization(np.full((1, 90, 386), np.nan))

    def test_impact_score_does_not_wait_for_long_context(self):
        detector = Mock()
        detector.net = nn.Linear(1, 1)
        detector.frame_features.return_value = torch.zeros(1, 250, 192)
        head = TemporalAlertHead()
        with torch.no_grad():
            for p in head.impact.parameters(): p.zero_()
            head.impact[-1].bias.fill_(10)
        result = TemporalAlertSession(detector, head).push(bytes(320000))
        self.assertEqual(result['status'], 'collecting')
        self.assertIsNone(result['alert_score'])
        self.assertGreater(result['impact_score'], .99)


if __name__ == '__main__':
    unittest.main()
