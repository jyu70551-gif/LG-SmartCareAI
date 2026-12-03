import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import audio_evidence
from test_pipeline import event

class AudioEvidenceTests(unittest.TestCase):
    def test_abnormal_context_is_merged_and_valid_wav(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(audio_evidence, 'ROOT', Path(folder)):
            clips = audio_evidence.save_clips(bytes(320000), [
                {**event(), 'onset': 2., 'offset': 3.},
                {**event(), 'onset': 3.5, 'offset': 4.}, event('door_lock', True)])
            self.assertEqual(len(clips), 1)
            self.assertEqual((clips[0]['start_s'], clips[0]['end_s']), (1., 5.))
            path = audio_evidence.clip_path(clips[0]['storage_key'])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), clips[0]['sha256'])
            with wave.open(str(path)) as audio:
                self.assertEqual((audio.getframerate(), audio.getnchannels(), audio.getnframes()), (16000, 1, 64000))

    def test_normal_only_audio_is_not_retained(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(audio_evidence, 'ROOT', Path(folder)):
            self.assertEqual(audio_evidence.save_clips(bytes(320000), [event('door_lock', True)]), [])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_storage_keys_cannot_escape_audio_directory(self):
        with self.assertRaises(ValueError): audio_evidence.clip_path('../outside.wav')

if __name__ == '__main__': unittest.main()
