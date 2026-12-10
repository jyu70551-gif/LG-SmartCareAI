import unittest
import numpy as np
import torch
from representative_event import LABELS,RepresentativeHead,choose_representatives,majority_decisions


class RepresentativeTests(unittest.TestCase):
    def test_three_metal_two_rattle_has_only_metal_pass(self):
        reps=[dict(label=x,score=.8) for x in ['coin_hits','rattle_buzz','coin_hits','coin_hits','rattle_buzz']]
        passed=[d['label'] for d in majority_decisions(reps) if d['passed']]
        self.assertEqual(passed,['coin_hits'])

    def test_normal_and_hold_never_alert(self):
        self.assertFalse(any(x['passed'] for x in majority_decisions([dict(label='hold')]*5)))
        self.assertFalse(any(x['passed'] for x in majority_decisions([dict(label='normal')]*5)))

    def test_uncertain_softmax_winner_is_held(self):
        p=np.array([[.1,.1,.1,.2,.3,.1,.1]])
        self.assertEqual(choose_representatives(p)[0]['label'],'hold')

    def test_one_label_per_window_and_softmax_shape(self):
        m=RepresentativeHead();z=m(torch.randn(2,250,192),torch.randn(2,140));self.assertEqual(z.shape,(2,7))
        rows=choose_representatives(z.softmax(-1).detach().numpy());self.assertEqual(len(rows),2)

    def test_non_normalized_scores_rejected(self):
        with self.assertRaises(ValueError):choose_representatives(np.ones((5,7)))


if __name__=='__main__':unittest.main()
