"""MIMII(Zenodo 3384388, Hitachi, CC BY-SA 4.0) 6 dB 펌프·밸브에서 필요한 클립만 내려받는다.

전체 zip(각 7~8 GB)을 받지 않고, HTTP 구간 요청으로 zip 목록을 읽은 뒤 고른 클립만 가져온다.
기계(id)마다 정상 N개·고장 N개, 8채널 중 0번 채널만 16 kHz WAV로 저장.
출력: data/mimii/<pump|valve>/<id>/<normal|abnormal>/<파일>.wav, data/mimii/SOURCE.md
실행: python tools/fetch_mimii.py [고장 N=15] [정상 N=15]   (자기 기준선 시험: 15 60)
"""
import sys, io, zipfile, struct, time, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, requests, soundfile as sf
from soundcare.config import DATA

URL = "https://zenodo.org/api/records/3384388/files/6_dB_{}.zip/content"
DST = DATA / "mimii"


def get_range(url, a, b):
    """구간 요청 1회. 429(분당 요청 제한)면 기다렸다 재시도. 요청 사이 0.6초 간격(분당 100회 이하)."""
    for k in range(20):
        time.sleep(0.6)
        try:
            r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=180)
        except requests.RequestException:
            time.sleep(5); continue
        if r.status_code == 206:
            return r.content
        time.sleep(30 if r.status_code == 429 else 5)
    raise RuntimeError(f"구간 요청 실패 {a}-{b}")


class HttpFile(io.RawIOBase):
    """구간 요청으로 읽는 원격 파일 (zipfile이 필요한 부분만 읽게)."""
    def __init__(self, url):
        r = requests.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
        self.url, self.size, self.pos = r.url, int(r.headers["Content-Range"].split("/")[1]), 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        b = get_range(self.url, self.pos, min(self.size, self.pos + n) - 1); self.pos += len(b)
        return b


def fetch(kind, n, n_normal=None):
    z = zipfile.ZipFile(HttpFile(URL.format(kind)))
    names = [x for x in z.namelist() if x.endswith(".wav")]
    rng = np.random.default_rng(0); todo = []
    for mid in sorted({x.split("/")[-3] for x in names}):
        for cond in ["normal", "abnormal"]:
            pool = sorted(x for x in names if f"/{mid}/{cond}/" in x)
            k = min(n_normal or n, len(pool)) if cond == "normal" else min(n, len(pool))
            have = [x for x in pool if (DST / kind / mid / cond / Path(x).name).exists()]   # 이미 받은 것 먼저
            rest = [x for x in pool if x not in set(have)]
            pick = have[:k] + list(rng.choice(rest, max(0, k - len(have)), replace=False))
            todo += [(x, mid, cond) for x in pick]

    url = z.fp.url if hasattr(z.fp, "url") else URL.format(kind)
    info = {i.filename: i for i in z.infolist()}
    done = 0
    for name, mid, cond in todo:
        out = DST / kind / mid / cond / Path(name).name
        if not out.exists():
            zi = info[name]                              # 로컬 헤더 + 데이터를 요청 1회로
            raw = get_range(url, zi.header_offset, zi.header_offset + 30 + len(zi.filename.encode()) + 1024 + zi.compress_size)
            fn_len, ex_len = struct.unpack("<HH", raw[26:30])
            data = raw[30 + fn_len + ex_len:30 + fn_len + ex_len + zi.compress_size]
            if zi.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            y, sr = sf.read(io.BytesIO(data), dtype="float32")
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, y[:, 0] if y.ndim > 1 else y, sr)
        done += 1
        if done % 20 == 0:
            print(f"{kind} {done}/{len(todo)}", flush=True)
    print(f"{kind} 완료 {len(todo)}개", flush=True)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15                 # 기계당 고장 클립 수
    n_normal = int(sys.argv[2]) if len(sys.argv) > 2 else n           # 기계당 정상 클립 수 (자기 기준선 시험은 60)
    DST.mkdir(parents=True, exist_ok=True)
    for kind in ["pump", "valve"]:
        fetch(kind, n, n_normal)
    (DST / "SOURCE.md").write_text(
        "# MIMII 일부\n\n출처: Purohit et al., MIMII Dataset (Hitachi, Ltd.), https://zenodo.org/records/3384388 , "
        "라이선스 CC BY-SA 4.0.\n\n6 dB 버전(공장 배경 소음이 가장 작음)의 펌프·밸브에서 기계(id)마다 "
        f"고장 {n}개·정상 {n_normal}개를 골라 8채널 중 0번 채널만 저장했다(변형: 채널 추출). 산업용 기계 녹음이며 세탁기 고장음이 아니다.\n",
        encoding="utf-8")
