"""STEP 1. 오디오(FLAC) → 1초 단위 대역 에너지(dB) 캐시.

23GB 원본을 한 번만 읽고, 정렬/구간 라벨링은 이 캐시로 반복한다.
출력: outputs/band_energy/<cycle>.npy  (float16, [T초, 24대역])
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from common import cycle_files, OUT, SR, BAND_EDGES

NFFT, HOP = 1024, 512
OUTDIR = OUT / "band_energy"


def one(item):
    cid, (flac, _) = item
    dst = OUTDIR / f"{cid}.npy"
    if dst.exists():
        return cid, "skip"
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    bidx = np.digitize(freqs, BAND_EDGES[1:-1])  # 0..23
    win = np.hanning(NFFT).astype(np.float32)
    rows = []
    # 60초 블록 단위로 스트리밍 (블록 = 정수 초)
    for blk in sf.blocks(flac, blocksize=SR * 60, dtype="float32"):
        n = len(blk) // SR
        if n == 0:
            break
        x = blk[: n * SR].reshape(n, SR)
        # 1초마다 프레임 STFT → 파워 평균
        idx = np.arange(0, SR - NFFT + 1, HOP)
        fr = x[:, idx[:, None] + np.arange(NFFT)] * win  # [n, F, NFFT]
        P = (np.abs(np.fft.rfft(fr, axis=-1)) ** 2).mean(1)  # [n, freq]
        E = np.stack([P[:, bidx == b].mean(1) for b in range(len(BAND_EDGES) - 1)], 1)
        rows.append(10 * np.log10(E + 1e-12))
    np.save(dst, np.concatenate(rows).astype(np.float16))
    return cid, "ok"


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    items = list(cycle_files().items())
    with ProcessPoolExecutor(12) as ex:
        for i, (cid, s) in enumerate(ex.map(one, items), 1):
            if i % 25 == 0 or i == len(items):
                print(f"{i}/{len(items)} {cid} {s}", flush=True)
