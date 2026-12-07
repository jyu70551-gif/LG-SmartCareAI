import unittest
import torch
from torch import nn
from separated_stage_event import SeparatedEventHead,phase_features
from context_event import ContextEventHead


class IndependentStageTests(unittest.TestCase):
    def test_inlet_exclusion_preserves_raw_and_does_not_block_other_stages(self):
        head=SeparatedEventHead(nn.Linear(192,9)).eval()
        h=torch.randn(5,250,192);f=torch.randn(5,250,5)
        stages=torch.cat([torch.eye(4),torch.full((1,4),.25)])
        with torch.no_grad():r=head(h,f,stages)
        self.assertTrue((r['event_logits'][0,:,3:5]==-30).all())
        torch.testing.assert_close(r['event_logits'][1:,:,3:5],r['raw_event_logits'][1:,:,3:5])
        torch.testing.assert_close(r['event_logits'][0,:,0],r['raw_event_logits'][0,:,0])
        old=ContextEventHead.forward(head,h)['event_logits']
        torch.testing.assert_close(r['event_logits'][:,:,[1,2,5,6,7,8]],old[:,:,[1,2,5,6,7,8]])

    def test_phase_input_matches_direct_stage_preprocessing(self):
        power=torch.rand(2,64,500)*10;mu=torch.randn(64,1);sd=torch.rand(64,1)+.1
        x=((power+1e-8).log()-mu)/sd
        expected=(power+1e-6).log().reshape(2,64,250,2).mean(-1).half().float().unsqueeze(1)
        torch.testing.assert_close(phase_features(x,mu,sd),expected,atol=.004,rtol=.002)


if __name__=='__main__':unittest.main()
