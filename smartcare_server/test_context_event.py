import unittest
import torch
from torch import nn
from context_event import ContextEventHead

class ContextHeadTests(unittest.TestCase):
    def test_zero_residual_preserves_original_events_exactly(self):
        base=nn.Linear(192,9);head=ContextEventHead(base).eval();frames=torch.randn(3,250,192)
        with torch.inference_mode():
            result=head(frames)
            self.assertTrue(torch.equal(result['event_logits'],base(frames)))
            torch.testing.assert_close(result['stage_probabilities'].sum(-1),torch.ones(3))

    def test_soft_context_can_change_event_output_without_hard_mask(self):
        base=nn.Linear(192,9);head=ContextEventHead(base).eval();frames=torch.zeros(1,250,192)
        with torch.no_grad():
            head.stage_embedding.weight.zero_();head.stage_embedding.weight[0,0]=1;head.stage_embedding.weight[1,0]=-1
            head.event_adapter[0].weight.zero_();head.event_adapter[0].bias.zero_();head.event_adapter[0].weight[0,192]=1
            head.event_adapter[-1].weight.zero_();head.event_adapter[-1].bias.zero_();head.event_adapter[-1].weight[0,0]=1
            inlet=head(frames,torch.tensor([[1.,0,0,0]]))['event_logits']
            wash=head(frames,torch.tensor([[0.,1,0,0]]))['event_logits']
        self.assertTrue(torch.all(inlet[:,:,0]>wash[:,:,0]))
        torch.testing.assert_close(inlet[:,:,1:],wash[:,:,1:])

    def test_invalid_context_is_rejected(self):
        head=ContextEventHead(nn.Linear(192,9)).eval()
        with self.assertRaises(ValueError):head(torch.zeros(1,250,192),torch.ones(1,4))
        with self.assertRaises(ValueError):head(torch.zeros(1,250,192),torch.full((1,4),float('nan')))

    def test_original_event_weights_stay_frozen(self):
        head=ContextEventHead(nn.Linear(192,9));result=head(torch.randn(2,250,192))
        result['event_logits'].square().mean().backward()
        self.assertTrue(all(p.grad is None for p in head.base_out.parameters()))
        self.assertTrue(any(p.grad is not None for p in head.event_adapter.parameters()))

if __name__=='__main__':unittest.main()
