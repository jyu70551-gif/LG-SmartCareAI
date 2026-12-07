import unittest
import torch
from temporal_stage import CausalStageGRU,causal_windows,WINDOWS


class TemporalStageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4);self.net=CausalStageGRU().eval()

    def test_streaming_batches_match_whole_recording_without_future_leakage(self):
        v=torch.randn(14,516)
        with torch.no_grad():
            w,n,_=causal_windows(v);whole=self.net(w,n)
            a,na,h=causal_windows(v[:4]);b,nb,h=causal_windows(v[4:10],h);c,nc,_=causal_windows(v[10:],h)
            streamed=torch.cat([self.net(a,na),self.net(b,nb),self.net(c,nc)])
            torch.testing.assert_close(whole,streamed)
            changed=v.clone();changed[8:]+=100
            w,n,_=causal_windows(changed);modified=self.net(w,n)
            torch.testing.assert_close(whole[:8],modified[:8])

    def test_padding_and_history_horizon_do_not_influence_prediction(self):
        v=torch.randn(12,516);w,n,h=causal_windows(v)
        self.assertEqual(len(h),WINDOWS-1)
        modified=w.clone();modified[0,1:]=100
        with torch.no_grad():torch.testing.assert_close(self.net(w,n)[0],self.net(modified,n)[0])
        v[:5]+=100;later,lens,_=causal_windows(v)
        with torch.no_grad():torch.testing.assert_close(self.net(w,n)[-1],self.net(later,lens)[-1])

    def test_new_session_has_no_previous_recording_history(self):
        first=torch.randn(8,516);second=torch.randn(1,516)
        _,_,history=causal_windows(first)
        reset,lengths,_=causal_windows(second)
        _,with_old,_=causal_windows(second,history)
        self.assertEqual(int(lengths[0]),1);self.assertEqual(int(with_old[0]),6)
        torch.testing.assert_close(reset[0,0],second[0])


if __name__=='__main__':unittest.main()
