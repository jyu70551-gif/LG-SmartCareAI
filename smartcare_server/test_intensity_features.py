import math
import unittest
import torch
from torch import nn
from intensity_features import intensity_features
from context_event import ContextEventHead


class IntensityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.mu=torch.zeros(64,1);self.sd=torch.ones(64,1)

    def test_global_gain_shifts_level_but_preserves_relative_features(self):
        x=torch.randn(2,64,500)
        a=intensity_features(x,self.mu,self.sd)
        b=intensity_features(x+6*math.log(10)/10,self.mu,self.sd)
        torch.testing.assert_close(b[:,:,0]-a[:,:,0],torch.full((2,250),6/80),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(a[:,:,1:],b[:,:,1:],atol=1e-6,rtol=1e-5)

    def test_transient_is_aligned_and_has_positive_rise(self):
        x=torch.zeros(1,64,500);x[:,:,100:102]+=2
        f=intensity_features(x,self.mu,self.sd)
        self.assertEqual(int(f[0,:,1].argmax()),50)
        self.assertGreater(float(f[0,50,2]),0)
        self.assertEqual(float(f[0,51,2]),0)

    def test_silence_floor_is_finite_and_has_no_relative_contrast(self):
        f=intensity_features(torch.full((1,64,500),math.log(1e-8)),self.mu,self.sd)
        self.assertTrue(torch.isfinite(f).all())
        torch.testing.assert_close(f[:,:,1:],torch.zeros(1,250,2))

    def test_undoes_channel_normalization(self):
        raw=torch.randn(1,64,500);mu=torch.randn(64,1);sd=torch.rand(64,1)+.1
        torch.testing.assert_close(intensity_features((raw-mu)/sd,mu,sd),intensity_features(raw,self.mu,self.sd),atol=1e-6,rtol=1e-5)

    def test_invalid_inputs_are_rejected(self):
        for x in [torch.zeros(1,64,499),torch.full((1,64,500),float('nan'))]:
            with self.assertRaises(ValueError):intensity_features(x,self.mu,self.sd)
        with self.assertRaises(ValueError):intensity_features(torch.zeros(1,64,500),self.mu,-self.sd)

    def test_strength_head_starts_at_original_output_and_validates_alignment(self):
        base=nn.Linear(192,9);head=ContextEventHead(base,intensity_dim=3).eval()
        frames=torch.randn(2,250,192);strength=torch.randn(2,250,3)
        with torch.inference_mode():
            torch.testing.assert_close(head(frames,intensity=strength)['event_logits'],base(frames),rtol=0,atol=0)
        with self.assertRaises(ValueError):head(frames)
        with self.assertRaises(ValueError):head(frames,intensity=strength[:,:249])

    def test_strength_is_a_learnable_input_not_a_threshold_gate(self):
        head=ContextEventHead(nn.Linear(192,9),intensity_dim=3).eval()
        frames=torch.zeros(1,250,192)
        with torch.no_grad():
            head.event_adapter[0].weight.zero_();head.event_adapter[0].bias.zero_()
            head.event_adapter[0].weight[0,201]=1  # relative strength channel
            head.event_adapter[-1].weight.zero_();head.event_adapter[-1].bias.zero_()
            head.event_adapter[-1].weight[3,0]=1
            weak=torch.zeros(1,250,3);strong=weak.clone();strong[:,:,1]=1
            a=head(frames,intensity=weak)['event_logits']
            b=head(frames,intensity=strong)['event_logits']
        torch.testing.assert_close(b[:,:,3]-a[:,:,3],torch.ones(1,250))
        torch.testing.assert_close(a[:,:,:3],b[:,:,:3])


if __name__=='__main__':unittest.main()
