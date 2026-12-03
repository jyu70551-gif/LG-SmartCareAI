import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from stage_detector import StageDetector, phase_context
from stage_model import FEATURE_CONFIG, STAGES, StageCNN, logmel, mel_transform


class StageTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        net = StageCNN('baseline')
        with torch.no_grad():
            net.head[1].weight.zero_()
            net.head[1].bias.copy_(torch.tensor([0., 0., 0., 4.]))
        torch.save({'net': net.state_dict(), 'architecture': 'baseline'}, self.folder/'best.pt')
        self.config = {'feature_config': FEATURE_CONFIG, 'classes': STAGES, 'architecture': 'baseline',
                       'weights_sha256': hashlib.sha256((self.folder/'best.pt').read_bytes()).hexdigest(),
                       'temperature': 1., 'threshold': .8, 'version': 'test-stage-v1'}
        self.save_config()
        self.pcm = (np.sin(np.arange(160000)*.1)*3000).astype('<i2').tobytes()

    def save_config(self):
        (self.folder/'config.json').write_text(json.dumps(self.config), encoding='utf-8')

    def test_rejects_corrupted_weights_and_preprocessing(self):
        self.config['classes'] = list(reversed(STAGES)); self.save_config()
        with self.assertRaisesRegex(ValueError, 'class order'): StageDetector(self.folder)
        self.config['classes'] = STAGES; self.config['weights_sha256'] = 'bad'; self.save_config()
        with self.assertRaisesRegex(ValueError, 'checksum'): StageDetector(self.folder)

    def test_confidence_rejection_silence_and_pcm_contract(self):
        detector = StageDetector(self.folder)
        result = detector.detect(self.pcm)
        self.assertEqual(result['stage_estimate'], 'spin')
        self.assertEqual(result['stage_source'], 'model')
        self.assertEqual(result['stage_model_version'], 'test-stage-v1')
        self.assertGreater(result['stage_confidence'], .9)
        self.assertEqual(detector.detect(bytes(320000))['stage_estimate'], 'unknown')
        with self.assertRaises(ValueError): detector.detect(bytes(320))
        self.config['threshold'] = .999; self.save_config()
        self.assertEqual(StageDetector(self.folder).detect(self.pcm)['stage_estimate'], 'unknown')

    def test_context_preserves_customer_conditions_and_timestamp(self):
        prediction = StageDetector(self.folder).detect(self.pcm)
        context = {'capture_started_at': 'clock', 'conditions': {'spin_rpm': 800}}
        combined = phase_context(context, prediction)
        self.assertEqual(combined['conditions'], context['conditions'])
        self.assertEqual(combined['capture_started_at'], 'clock')
        self.assertNotIn('stage_source', context)
        for source in ['customer', 'device', 'test_metadata']:
            explicit = {**context, 'stage_source': source, 'stage_estimate': 'wash'}
            self.assertEqual(phase_context(explicit, prediction), explicit)

    def test_train_inference_feature_parity(self):
        detector = StageDetector(self.folder)
        wave = np.frombuffer(self.pcm, dtype='<i2').astype(np.float32)/32768.
        cached = logmel(wave, mel_transform())
        raw_feature = logmel(wave, detector.transform)
        np.testing.assert_array_equal(cached, raw_feature)
        self.assertEqual(cached.shape, (64, 250))


if __name__ == '__main__': unittest.main()
