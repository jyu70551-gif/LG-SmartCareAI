import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import alert_policy
from detector import CLASSES, NORMAL

POSTPROC = json.loads((Path(__file__).parent / 'assets/postproc.json').read_text())


def event(label='coin_hits', normal=False, score=.99):
    return dict(label=label, normal=normal, onset=1, offset=3, score=score)


def strong(label, frames=250, value=1.0):
    probs = np.zeros((250, len(CLASSES))); probs[:frames, CLASSES.index(label)] = value
    return probs


class AlertPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = alert_policy.load_policy()

    def test_shipped_policy_covers_abnormal_types_and_is_not_looser_than_detector(self):
        rules = self.policy['rules']
        self.assertEqual(set(rules), {c for c in CLASSES if c not in NORMAL})
        for label, rule in rules.items():
            self.assertGreaterEqual(rule['threshold'], POSTPROC[label]['thr'])

    def test_short_or_weak_evidence_does_not_count(self):
        rule = self.policy['rules']['snag_squeal']
        rules = {'snag_squeal': rule}
        self.assertEqual(alert_policy.window_hits(strong('snag_squeal'), CLASSES, POSTPROC, rules), {'snag_squeal'})
        self.assertEqual(alert_policy.window_hits(strong('snag_squeal', value=rule['threshold'] - .01), CLASSES, POSTPROC, rules), set())
        if rule['min_frames'] > 1:
            short = strong('snag_squeal', frames=rule['min_frames'] - 1)
            self.assertEqual(alert_policy.window_hits(short, CLASSES, POSTPROC, rules), set())

    def test_notifies_once_after_repeats(self):
        gate = alert_policy.WashRepeatPolicy(self.policy, CLASSES, POSTPROC)
        repeats = self.policy['rules']['coin_hits']['repeats']
        decisions = [gate.decide([event('door_lock', True), event()], strong('coin_hits')) for _ in range(repeats + 2)]
        self.assertEqual([d[1] for d in decisions].count('notify'), 1)
        self.assertEqual(decisions[repeats - 1][1], 'notify')
        self.assertTrue(all(d[0] == 'normal' for d in decisions))

    def test_detection_without_policy_evidence_is_cooldown(self):
        gate = alert_policy.WashRepeatPolicy(self.policy, CLASSES, POSTPROC)
        for _ in range(30):
            self.assertEqual(gate.decide([event()], np.zeros((250, len(CLASSES)))), ['cooldown'])

    def test_types_count_separately(self):
        gate = alert_policy.WashRepeatPolicy(self.policy, CLASSES, POSTPROC)
        for _ in range(self.policy['rules']['coin_hits']['repeats'] - 1):
            gate.decide([event()], strong('coin_hits'))
        self.assertEqual(gate.decide([event('rattle_buzz')], strong('rattle_buzz')), ['cooldown'])

    def test_immediate_mode_and_invalid_mode(self):
        gate = alert_policy.ImmediateAlertGate()
        self.assertEqual(gate.decide([event('door_lock', True), event(), event()]), ['normal', 'notify', 'cooldown'])
        with patch.dict(os.environ, {'EVENT_ALERT_POLICY': 'immediate'}):
            self.assertEqual(alert_policy.policy_mode(), 'immediate')
        with patch.dict(os.environ, {'EVENT_ALERT_POLICY': 'sometimes'}):
            with self.assertRaises(ValueError): alert_policy.policy_mode()

    def test_invalid_policy_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'policy.json'
            path.write_text(json.dumps({'format': 'wash-repeat-v1', 'rules': {'coin_hits': {
                'threshold': 1.5, 'min_frames': 1, 'repeats': 1}}}), encoding='utf-8')
            with self.assertRaises(ValueError): alert_policy.load_policy(path)
            path.write_text(json.dumps({'format': 'other', 'rules': {}}), encoding='utf-8')
            with self.assertRaises(ValueError): alert_policy.load_policy(path)
            other = dict(self.policy, model={'weights_sha256_16': '0' * 16})
            path.write_text(json.dumps(other), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'different best.pt'): alert_policy.load_policy(path)

    def test_benchmark_uses_the_same_window_rule_as_the_server(self):
        import evaluate_wash_alerts as bench
        rng = np.random.default_rng(0)
        abn = list(self.policy['rules'])
        probs = rng.beta(.3, .3, size=(20, 250, len(CLASSES))).astype(np.float32)
        A = bench.active_frames(probs, abn, CLASSES, POSTPROC)
        for ti, label in enumerate(abn):
            for j, thr in enumerate(bench.THR):
                if thr < POSTPROC[label]['thr']: continue
                for d in (1, 25):
                    rules = {label: dict(threshold=float(thr), min_frames=d, repeats=1)}
                    expected = [label in alert_policy.window_hits(p, CLASSES, POSTPROC, rules) for p in probs]
                    self.assertEqual(list(A[:, ti, j] >= d), expected)


if __name__ == '__main__':
    unittest.main()
