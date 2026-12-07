import math,unittest
import torch
from torch import nn
from context_event import ContextEventHead
from spectral_context_event import inlet_spectral_features,SpectralContextHead,TargetedContextHead


class SpectralTests(unittest.TestCase):
    def test_high_band_energy_is_greater_for_high_frequency_input(self):
        x=torch.full((2,64,500),math.log(1e-8));x[0,5,:]=0;x[1,60,:]=0
        f=inlet_spectral_features(x,torch.zeros(64,1),torch.ones(64,1))
        self.assertGreater(float(f[1,:,0].mean()),float(f[0,:,0].mean()))
        self.assertGreater(float(f[1,:,2].mean()),float(f[0,:,2].mean()))

    def test_gain_invariance_and_time_alignment(self):
        power=torch.rand(2,64,500)+.1;mu=torch.randn(64,1);sd=torch.rand(64,1)+.1
        a=inlet_spectral_features((power.log()-mu)/sd,mu,sd)
        b=inlet_spectral_features(((power*4).log()-mu)/sd,mu,sd)
        self.assertEqual(a.shape,(2,250,5));torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-4)

    def test_silence_and_invalid_input(self):
        f=inlet_spectral_features(torch.full((1,64,500),math.log(1e-8)),torch.zeros(64,1),torch.ones(64,1))
        torch.testing.assert_close(f,torch.zeros_like(f))
        with self.assertRaises(ValueError):inlet_spectral_features(torch.zeros(1,64,499),torch.zeros(64,1),torch.ones(64,1))

    def test_nearly_pure_high_band_stays_finite(self):
        x=torch.full((1,64,500),math.log(1e-8));x[:,50:,:]=torch.rand(1,14,500)*10
        self.assertTrue(torch.isfinite(inlet_spectral_features(x,torch.zeros(64,1),torch.ones(64,1))).all())

    def test_new_spectral_path_starts_at_existing_context_output(self):
        old=ContextEventHead(nn.Linear(192,9)).eval();new=SpectralContextHead(old.base_out).eval()
        new.load_state_dict(old.state_dict(),strict=False);h=torch.randn(2,250,192)
        with torch.inference_mode():torch.testing.assert_close(old(h)['event_logits'],new(h,torch.randn(2,250,5))['event_logits'],rtol=0,atol=0)

    def test_spectral_residual_changes_only_inlet(self):
        model=SpectralContextHead(nn.Linear(192,9)).eval();h=torch.zeros(1,250,192)
        with torch.no_grad():
            model.inlet_adapter[0].weight.zero_();model.inlet_adapter[0].bias.zero_();model.inlet_adapter[0].weight[0,0]=1
            model.inlet_adapter[-1].weight.zero_();model.inlet_adapter[-1].bias.zero_();model.inlet_adapter[-1].weight[0,0]=1
            a=model(h,torch.zeros(1,250,5))['event_logits'];b=model(h,torch.ones(1,250,5))['event_logits']
        self.assertTrue(torch.all(b[:,:,0]>a[:,:,0]));torch.testing.assert_close(a[:,:,1:],b[:,:,1:])

    def test_targeted_updates_cannot_change_other_six_event_logits(self):
        head=TargetedContextHead(nn.Linear(192,9)).eval();h=torch.randn(2,250,192);f=torch.randn(2,250,5)
        with torch.no_grad():before=head(h,f)['event_logits'].clone()
        opt=torch.optim.Adam([p for p in head.parameters() if p.requires_grad],lr=.01)
        loss=head(h,f)['event_logits'][:,:,[0,3,4]].mean();opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():after=head(h,f)['event_logits']
        torch.testing.assert_close(before[:,:,[1,2,5,6,7,8]],after[:,:,[1,2,5,6,7,8]],rtol=0,atol=0)
        self.assertFalse(torch.equal(before[:,:,[0,3,4]],after[:,:,[0,3,4]]))


if __name__=='__main__':unittest.main()
