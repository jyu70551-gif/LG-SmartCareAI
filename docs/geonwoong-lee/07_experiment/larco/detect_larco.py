"""LARCO 265회를 10초 단위로 현재 서버 이벤트 모델(best.pt)에 넣어 이벤트 목록 저장."""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np, soundfile as sf
B = os.path.join(os.environ["USERPROFILE"], "Desktop", "3rd Project", "LARCO")
SRV = os.environ.get("SMARTCARE_SERVER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "smartcare_server"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "events")
det = None
def one(path):
    global det
    import torch, torchaudio
    torch.set_num_threads(1)
    if det is None:
        sys.path.insert(0, SRV)
        from detector import Detector
        det = Detector()
        torch.set_num_threads(1)
    cid = os.path.basename(path)[:-5]
    o = os.path.join(OUT, cid + ".json")
    if os.path.exists(o):
        return cid, "skip"
    ev = []
    with sf.SoundFile(path) as f:
        sr = f.samplerate; k = 0
        while True:
            y = f.read(10 * sr, dtype="float32")
            if len(y) < 10 * sr: break
            y = torchaudio.functional.resample(torch.from_numpy(y), sr, 16000).numpy()[:160000]
            for e in det.detect((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()):
                ev.append([k * 10, e["label"], float(e["onset"]), float(e["offset"]), bool(e["normal"])])
            k += 1
    json.dump({"windows": k, "events": ev}, open(o, "w"))
    return cid, k
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(B, "audio", "washing_machine", "*", "*", "*.flac")))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for i, r in enumerate(p.imap_unordered(one, files), 1):
            print(i, r, flush=True)
    print("ALLDONE")
