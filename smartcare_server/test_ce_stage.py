"""CE 단계 모델: 가중치 무결성, 스트리밍=일괄 일치(수용영역 1,026초 넘는 입력), 한 파일 모드 출력 형식."""
import unittest

import numpy as np

from ce_stage import COMPAT4, PH7, RECEPTIVE_S, CEStage


class CEStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = CEStage()
        rng = np.random.RandomState(0)
        n = (RECEPTIVE_S // 10 + 8) * 10  # 수용영역보다 길게 → 과거 버퍼 자르기까지 확인
        env = np.repeat(rng.uniform(0.01, 0.3, n), 16000).astype(np.float32)
        cls.wave = (rng.randn(n * 16000).astype(np.float32) * env)

    def test_streaming_matches_batch(self):
        s, final = self.model.session(), {}
        for a in range(0, len(self.wave), 160000):
            for r in s.push(self.wave[a:a + 160000]):
                if r['final']:
                    final[r['start_s']] = r['seconds']
        batch = {r['start_s']: r for r in self.model.session().push(self.wave)}
        self.assertGreater(len(final), RECEPTIVE_S // 10)
        for k, sec in final.items():
            self.assertTrue(batch[k]['final'])
            self.assertEqual(sec, batch[k]['seconds'])

    def test_single_clip_output(self):
        out = self.model.session(mid_cycle=True).push(self.wave[:800000])
        self.assertEqual([r['start_s'] for r in out], [0, 10, 20, 30, 40])
        self.assertEqual([r['final'] for r in out], [True, True, True, True, False])
        for r in out:
            self.assertIn(r['stage'], PH7)
            self.assertEqual(r['label'], COMPAT4[r['stage']])
            self.assertIsNone(r['after_first_spin'])
            self.assertAlmostEqual(sum(r['action_probabilities'].values()), 1, places=2)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            self.model.session().push(np.zeros(12345, np.float32))
        with self.assertRaises(ValueError):
            self.model.session().push(np.full(160000, np.nan, np.float32))
        self.model.verify_unchanged()


if __name__ == '__main__':
    unittest.main()
