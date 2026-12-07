import unittest
from pathlib import Path
import tempfile
import torch
from panns_event import PannsEventHead,PannsDetector,load_official_state


class PannsHeadTests(unittest.TestCase):
    def test_temporal_output_and_stage_distribution(self):
        torch.manual_seed(42);model=PannsEventHead().eval()
        with torch.inference_mode():r=model(torch.randn(2,125,2304))
        self.assertEqual(r['event_logits'].shape,(2,250,9))
        torch.testing.assert_close(r['stage_probabilities'].sum(-1),torch.ones(2))

    def test_invalid_shape_and_nan_are_rejected(self):
        model=PannsEventHead().eval()
        for x in [torch.zeros(1,124,2304),torch.full((1,125,2304),float('nan'))]:
            with self.assertRaises(ValueError):model(x)

    def test_event_loss_trains_context_path(self):
        torch.manual_seed(42);model=PannsEventHead().eval()
        model(torch.randn(1,125,2304))['event_logits'].square().mean().backward()
        self.assertGreater(float(model.stage_embedding.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.stage_head[-1].weight.grad.abs().sum()),0)

    def test_no_context_control_disables_event_gradient_into_stage_branch(self):
        model=PannsEventHead(use_context=False).eval()
        model(torch.randn(1,125,2304))['event_logits'].square().mean().backward()
        self.assertIsNone(model.stage_embedding.weight.grad)
        self.assertIsNone(model.stage_head[-1].weight.grad)

    def test_unknown_pretrained_checkpoint_is_rejected_before_unpickling(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'weights.pth';path.write_bytes(b'not the official checkpoint')
            with self.assertRaisesRegex(ValueError,'MD5 mismatch'):load_official_state(path)

    def test_invalid_pcm_length_is_rejected_before_encoder_use(self):
        model=PannsDetector.__new__(PannsDetector)
        with self.assertRaisesRegex(ValueError,'exactly 10 seconds'):model.detect_with_context(bytes(32000))


if __name__=='__main__':unittest.main()
