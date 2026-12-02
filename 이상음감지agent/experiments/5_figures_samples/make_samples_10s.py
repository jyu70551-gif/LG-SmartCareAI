"""정상음/고장음 10초 샘플 만들기 (LARCO BWM5381IX: 정상기 becken / 고장기 becken-flt).

같은 조건(코스|온도|무게) 짝 N_PAIRS개에서, 사이클마다
  - 급수·세탁·배수 구간에서 10초 1개씩 (센서로 검증된 구간표 segments.csv의 가운데)
  - 탈수 정속 구간(step15, 소리로 찾은 구간)마다 가운데 10초 1개 ← 고장 차이(회전 속도 약 1% 느림)가 드러나는 곳
출력: data/samples_10s/normal/*.wav, data/samples_10s/fault/*.wav, data/samples_10s/manifest.csv
원본 FLAC은 읽기만 한다.
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf
from common import OUT, DATA, SR, AUDIO_META, cycle_files
from step11_rpm_analysis import centers_from, MIN_SHARP, MIN_DUR

CLIP = 10
KEYS = ["cotton|40|6", "cotton|60|4", "cotton|30|8", "cotton|0|10", "eco|40-60|6"]
DST = DATA / "samples_10s"

if __name__ == "__main__":
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am = am.set_index("cycle"); am = am[am.machine.str.contains("BWM5381")]
    am["key"] = am.program_name + "|" + am.program_heat.astype(str) + "|" + am.target_load.astype(str)
    seg = pd.read_csv(OUT / "segments.csv")
    pl = pd.read_csv(OUT / "step15_plateaus.csv")
    pl = pl[(pl.sharp >= MIN_SHARP) & (pl.end - pl.start >= MIN_DUR) & (np.abs(pl.rpm / 1500 - 1) > 0.01)]
    C = centers_from(pl[pl.cycle.isin(am[am.state == "new"].index)].rpm.values, min_n=5)   # 정상기 공칭 단계(표시용)
    cf = cycle_files()
    rows = []
    for key in KEYS:
        for state, sub in [("new", "normal"), ("faulty", "fault")]:
            cand = [c for c in am[(am.key == key) & (am.state == state)].index if c in set(seg.cycle)]
            if not cand:
                continue
            cid = sorted(cand)[0]
            clips = []
            s = seg[seg.cycle == cid]
            for stage, st in [("급수", "fill"), ("세탁", "wash"), ("배수", "drain")]:
                g = s[(s.stage == stage) & (s.dur >= CLIP)]
                if len(g):
                    r = g.loc[g.dur.idxmax()]; mid = (r.start + r.end) // 2
                    clips.append((st, stage, mid - CLIP // 2, np.nan, np.nan))
            for k, r in enumerate(pl[pl.cycle == cid].sort_values("start").itertuples()):
                near = np.abs(r.rpm / C - 1); step = C[near.argmin()]
                if near.min() >= 0.03:
                    continue
                mid = (r.start + r.end) // 2
                clips.append((f"spin{int(round(step)):04d}", "탈수 정속", mid - CLIP // 2, round(r.rpm, 1), round(r.rpm / step, 4)))
            (DST / sub).mkdir(parents=True, exist_ok=True)
            tag = cid.replace("wm_", "").replace("_BWM5381IX", "")
            for i, (st, stage, t0, rpm, ratio) in enumerate(clips):
                x, _ = sf.read(cf[cid][0], start=int(t0) * SR, stop=(int(t0) + CLIP) * SR, dtype="int16")
                name = f"{tag}_{i:02d}_{st}.wav"
                sf.write(DST / sub / name, x, SR, subtype="PCM_16")
                rows.append(dict(file=f"{sub}/{name}", label="정상음" if sub == "normal" else "고장음",
                                 cycle=cid, condition=key, stage=stage, start_s=int(t0), dur_s=CLIP,
                                 rpm=rpm, slowness=ratio))
    man = pd.DataFrame(rows)
    man.to_csv(DST / "manifest.csv", index=False, encoding="utf-8-sig")
    print(man.groupby(["label", "stage"]).size().to_string())
    print("느림 지수(탈수 정속) 중앙값:", man.groupby("label").slowness.median().round(4).to_dict())
