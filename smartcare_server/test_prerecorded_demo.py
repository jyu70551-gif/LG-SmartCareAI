import io,unittest
import numpy as np
import soundfile as sf
from serve_prerecorded_demo import decode_input


class FileDecodeTests(unittest.TestCase):
    def wav(self,samples,sr=16000):
        f=io.BytesIO();sf.write(f,samples,sr,format='WAV',subtype='PCM_16');return f.getvalue()

    def test_exact_50_second_pcm_preserved(self):
        x=np.tile(np.arange(-100,100,dtype=np.int16),4000);y,duration=decode_input(self.wav(x))
        np.testing.assert_array_equal(x,y);self.assertEqual(duration,50)

    def test_short_or_invalid_file_rejected(self):
        for data in [b'',b'not audio',self.wav(np.zeros(16000))]:
            with self.assertRaises(ValueError):decode_input(data)

    def test_stereo_50_seconds_resampled_to_model_input(self):
        x=np.zeros((400000,2));y,duration=decode_input(self.wav(x,8000))
        self.assertEqual(y.shape,(800000,));self.assertEqual(duration,50)


if __name__=='__main__':unittest.main()
