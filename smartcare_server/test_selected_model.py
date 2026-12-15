"""Selected artifact integrity, cold inference and deployment boundaries."""
import json,unittest
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from representative_runtime import RepresentativeEvaluator
from audio_model_utils import sha


class SelectedModelTests(unittest.TestCase):
    def test_bundle_is_selected_and_portable(self):
        root=Path(__file__).parent;selected=json.loads((root/'selected_model.json').read_text(encoding='utf8'))
        folder=root/selected['bundle'];bundle=json.loads((folder/'bundle.json').read_text(encoding='utf8'))
        self.assertEqual(sha(folder/'bundle.json'),selected['bundle_sha256'])
        self.assertEqual(selected['model'],'representative_joint_v1')
        for name,digest in bundle['files'].items():self.assertEqual(sha(folder/name),digest)
        model=RepresentativeEvaluator();result=model.evaluate(np.zeros(800000,dtype=np.int16),'cold_smoke')
        self.assertEqual(len(result['window_representatives']),5)
        self.assertLessEqual(sum(d['passed'] for d in result['decisions']),1)
        model.verify_unchanged()

    def test_server_starts_without_local_outputs_and_rejects_invalid_input(self):
        from serve_prerecorded_demo import create_app
        with TestClient(create_app()) as client:
            result=client.get('/api/examples').json()
            self.assertEqual(result['model'],'representative_joint_v1')
            self.assertEqual(result['examples'],[])
            self.assertFalse(result['examples_available'])
            self.assertEqual(client.post('/api/analyze',content=b'not wav').status_code,422)
            self.assertEqual(client.post('/api/analyze-example',json={'id':'../model.pt'}).status_code,404)


if __name__=='__main__':unittest.main()
