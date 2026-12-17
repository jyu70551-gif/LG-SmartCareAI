"""Wash-level alert policy for CRNN event detections.

A single 10-second detection is not enough to notify. For each abnormal sound type the policy counts
10-second windows in which the type's frame probability is at or above its `threshold` for at least
`min_frames` 40 ms frames (after the detector's own median filter). When a type reaches `repeats`
such windows in one wash session, one notification is sent for that type.

The rules in assets/alert_policy.json are fitted by evaluate_wash_alerts.py on full normal washes and
synthetic events. They are not calibrated fault probabilities. EVENT_ALERT_POLICY=immediate restores
the previous behaviour (notify the first abnormal detection of each type).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DEFAULT_POLICY = Path(__file__).parent / 'assets' / 'alert_policy.json'
DECISIONS = ('normal', 'cooldown', 'notify')   # cooldown: recorded, not notified (below repeats or already notified)


def load_policy(path=None, assets=DEFAULT_POLICY.parent):
    """Load and validate a policy. Rules fitted for other CRNN weights or post-processing are refused."""
    policy = json.loads(Path(path or DEFAULT_POLICY).read_text(encoding='utf-8'))
    if policy.get('format') != 'wash-repeat-v1':
        raise ValueError('Unsupported alert policy format')
    for label, rule in policy['rules'].items():
        if not 0 < float(rule['threshold']) < 1 or int(rule['min_frames']) < 1 or int(rule['repeats']) < 1:
            raise ValueError(f'Invalid alert rule for {label}')
    for key, name in (('weights_sha256_16', 'best.pt'), ('postproc_sha256_16', 'postproc.json')):
        expected = policy.get('model', {}).get(key)
        if expected and hashlib.sha256((Path(assets) / name).read_bytes()).hexdigest()[:16] != expected:
            raise ValueError(f'Alert policy was fitted for a different {name}; rerun evaluate_wash_alerts.py fit --write-policy')
    return policy


def window_hits(probs, classes, postproc, rules):
    """Labels whose evidence in this 10 s window meets their rule. probs: [frames, classes]."""
    from scipy.ndimage import median_filter
    probs = np.asarray(probs)
    if probs.ndim != 2 or probs.shape[1] != len(classes):
        raise ValueError('Expected per-frame probabilities for every class')
    hits = set()
    for label, rule in rules.items():
        active = median_filter((probs[:, classes.index(label)] >= float(rule['threshold'])).astype(np.uint8),
                               size=postproc[label]['med'], mode='constant')
        if int(active.sum()) >= int(rule['min_frames']):
            hits.add(label)
    return hits


class ImmediateAlertGate:
    """Previous behaviour: notify the first abnormal detection of each label in a session."""
    name = 'immediate'

    def __init__(self):
        self.seen = set()

    def allow(self, event, audio_time=None):
        if event['normal'] or event['label'] in self.seen:
            return False
        self.seen.add(event['label'])
        return True

    def decide(self, events, probs=None):
        return [('notify' if self.allow(e) else 'normal' if e['normal'] else 'cooldown') for e in events]


class WashRepeatPolicy:
    """Notify a label once per session after `repeats` qualifying windows; other detections are cooldown."""
    name = 'wash-repeat'

    def __init__(self, policy, classes, postproc):
        self.rules, self.classes, self.postproc = policy['rules'], list(classes), postproc
        self.counts, self.notified = {}, set()

    def decide(self, events, probs):
        decisions = ['normal' if e['normal'] else 'cooldown' for e in events]
        for label in sorted(window_hits(probs, self.classes, self.postproc, self.rules)):
            self.counts[label] = self.counts.get(label, 0) + 1
            if self.counts[label] < int(self.rules[label]['repeats']) or label in self.notified:
                continue
            candidates = [i for i, e in enumerate(events) if e['label'] == label and not e['normal']]
            if candidates:   # rule thresholds are never below the detector's, so an event exists
                decisions[max(candidates, key=lambda i: events[i]['score'])] = 'notify'
                self.notified.add(label)
        return decisions


def policy_mode():
    mode = os.getenv('EVENT_ALERT_POLICY', 'wash-repeat').strip().lower()
    if mode not in ('wash-repeat', 'immediate'):
        raise ValueError('EVENT_ALERT_POLICY must be wash-repeat or immediate')
    return mode


def make_alert_policy(policy, classes, postproc):
    """policy=None (immediate mode) restores the previous first-detection behaviour."""
    return ImmediateAlertGate() if policy is None else WashRepeatPolicy(policy, classes, postproc)
