"""시뮬레이터 시연용 이상음 진단 (시안): 아두이노 버튼 → 실제 소리 모델(smartcare_server CRNN) 판정.

smartcare_server 의 이벤트음 모델(detector.py, assets/best.pt)을 DB·푸시 없이 그대로 불러 10초 음원을 판정한다.
torch·torchaudio 가 필요해 smartcare_server/.venv 의 파이썬으로 실행한다(저장소 최상위 .venv 와 torch 버전이 다름).
sound_chat.py --serve 가 이 파일을 작업 프로세스(--worker)로 띄워 한 줄 JSON 으로 주고받는다.

시연 음원 (2026-12-04 결정):
- coin: smartcare_server/assets/demo_coin.flac (서버팀 검증 음원, 모델이 금속 충돌음으로 판정)
- bearing: washer-simulator/public/audio/bearing.wav (시뮬레이터 합성음). 모델이 베어링으로 판정하지 못하면 그 결과를 그대로 보인다.

실행: smartcare_server/.venv/Scripts/python.exe sim_diagnose.py coin   # 한 번 판정해서 출력
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SERVER = os.path.join(ROOT, "smartcare_server")
SOUNDS = {
    "coin": os.path.join(SERVER, "assets", "demo_coin.flac"),
    "bearing": os.path.join(ROOT, "washer-simulator", "public", "audio", "bearing.wav"),
}
SR, N = 16000, 160000  # 모델 입력: 16kHz 모노 10초


def _load(path):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio.functional as F
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = F.resample(torch.from_numpy(y), sr, SR).numpy()
    return np.resize(y, N) if len(y) < N else y[:N]  # 짧으면 반복해서 10초로


class Diagnoser:
    def __init__(self):
        sys.path.insert(0, SERVER)
        from detector import Detector
        self.detector = Detector()

    def run(self, sound, save=None):
        import numpy as np
        import soundfile as sf
        if sound not in SOUNDS:
            raise ValueError(f"알 수 없는 시연 소리예요: {sound}")
        y = _load(SOUNDS[sound])
        events = [e for e in self.detector.detect((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()) if not e["normal"]]
        groups = {}
        for e in events:
            g = groups.setdefault(e["label"], {"label": e["label"], "count": 0, "max_score": 0.0, "first_s": e["onset"], "last_s": e["offset"]})
            g["count"] += 1
            g["max_score"] = max(g["max_score"], e["score"])
            g["last_s"] = max(g["last_s"], e["offset"])
        ranked = sorted(groups.values(), key=lambda g: (-g["max_score"], -g["count"]))
        if save:
            sf.write(save, y, SR)
        return {"sound": sound, "audio": os.path.relpath(SOUNDS[sound], ROOT).replace("\\", "/"),
                "model": "smartcare_server 이벤트음 CRNN (assets/best.pt)", "groups": ranked,
                "top": ranked[0]["label"] if ranked else None}


def worker():
    d = Diagnoser()
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            out = d.run(req.get("sound"), req.get("save"))
        except Exception as exc:  # 한 요청 실패가 작업 프로세스를 끝내지 않도록
            out = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        d = Diagnoser()
        for s in sys.argv[1:] or SOUNDS:
            print(json.dumps(d.run(s), ensure_ascii=False))
