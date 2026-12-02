"""블라인드 퀴즈 키트: 정상 녹음 vs 더미 고장음 30초 클립 24개.

- 출처: becken BWM5381IX 정상기에서 기준(처음 세탁·코스별 기준)에 쓰지 않은 세탁. 실제 고장 녹음은 없다.
- 12개는 정상 그대로, 12개는 더미 고장 성분(합성 S 또는 raw 변형 R)을 SNR 0 또는 -6 dB로 섞음.
- 단계 배분: 급수 6, 세탁 6, 배수(탈수 전) 6, 탈수 정속 6. 고장 성분은 그 단계에 맞는 시나리오만 쓴다.
- 모든 클립은 같은 RMS로 맞춰 '크기'로 답을 알 수 없게 한다.
출력: data/blind_quiz/Q01.wav..Q24.wav, 답안지.csv, _정답_채점전에_열지_마세요.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf
from common import OUT, SR, cycle_files, AUDIO_META, DATA
from fault_scenarios import make as make_s, mix
from raw_fault_scenarios import make as make_r
from step23a_dense_features import D
from step23b_course_baseline_events import load
from step24_synthetic_fault_eval import contiguous_span
from sound_judge import Judge

MACHINE = "becken_BWM5381IX"
DST = DATA / "blind_quiz"
L = 30
FAULTS = {"급수": ["S6_valve", "R6_valve"], "세탁": ["S2_object", "R2_object"], "배수": ["S3_pump", "R3_pump"],
          "탈수": ["S1_bearing", "S4_damper", "S5_belt", "R1_bearing", "R4_damper", "R5_motor"]}
KOR = {"S1_bearing": "베어링 마모(합성)", "S2_object": "이물질 걸림(합성)", "S3_pump": "배수펌프 막힘(합성)", "S4_damper": "댐퍼 불량(합성)",
       "S5_belt": "벨트 끼익(합성)", "S6_valve": "급수밸브 떨림(합성)", "R1_bearing": "베어링 마모(raw 변형)", "R2_object": "이물질 걸림(raw 변형)",
       "R3_pump": "배수펌프 막힘(raw 변형)", "R4_damper": "댐퍼 불량(raw 변형)", "R5_motor": "모터·기어 이상(raw 변형)", "R6_valve": "급수밸브 떨림(raw 변형)"}
rng = np.random.default_rng(7)

if __name__ == "__main__":
    DST.mkdir(exist_ok=True)
    J = Judge(MACHINE)
    seg = pd.read_csv(OUT / "segments.csv")
    pl = pd.read_csv(OUT / "step15_plateaus.csv")
    pl = pl[(pl.sharp >= 15) & (pl.end - pl.start >= L + 4) & pl.rpm.between(350, 1480)]
    plan = [(st, i % 2 == 1) for st in ["급수", "세탁", "배수", "탈수"] for i in range(6)]
    rng.shuffle(plan)
    rows, used = [], set()
    cyc = list(rng.permutation(J.judged_cycles))
    for q, (stage, is_fault) in enumerate(plan, 1):
        for _ in range(200):
            c = cyc[rng.integers(len(cyc))]
            F, S, st = load(c)
            if stage == "탈수":
                p = pl[pl.cycle == c]
                if not len(p): continue
                r = p.iloc[rng.integers(len(p))]; t0 = int(r.start) + 2; f_rot = r.rpm / 60
            elif stage == "배수":
                sg = seg[(seg.cycle == c) & (seg.stage == "배수") & (seg.dur >= L + 2)]
                if not len(sg): continue
                r = sg.iloc[rng.integers(len(sg))]; t0 = int(r.start) + 1; f_rot = 1.0
            else:
                sp = contiguous_span(S, st, {"급수": 0, "세탁": 1}[stage], max_w=L // 3, min_w=L // 3)
                if sp is None: continue
                t0, f_rot = sp[0], 0.8
            if (c, t0 // 300) in used: continue
            used.add((c, t0 // 300)); break
        y, _ = sf.read(cycle_files()[c][0], start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
        scn, snr = "-", "-"
        if is_fault:
            scn = FAULTS[stage][rng.integers(len(FAULTS[stage]))]; snr = int(rng.choice([0, -6]))
            comp = (make_s if scn[0] == "S" else make_r)(scn, len(y), SR, f_rot, rng)
            y = mix(y, comp, snr)
        y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * 0.05
        y = y / max(1.0, np.abs(y).max() / 0.99)
        sf.write(DST / f"Q{q:02d}.wav", y.astype(np.float32), SR)
        rows.append(dict(번호=f"Q{q:02d}", 정답="고장(더미)" if is_fault else "정상", 시나리오=KOR.get(scn, "-"), SNR_dB=snr,
                         실제단계=stage, 코스=J.courses[c], 세탁=c, 시작초=t0))
        print(f"Q{q:02d} 생성", flush=True)
    pd.DataFrame(rows).to_csv(DST / "_정답_채점전에_열지_마세요.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dict(번호=[r["번호"] for r in rows], 내답_정상또는고장="", 확신_1에서5="", 메모="")).to_csv(
        DST / "답안지.csv", index=False, encoding="utf-8-sig")
    (DST / "README.md").write_text(
        "# 블라인드 퀴즈: 정상 vs 더미 고장\n\n1. Q01~Q24.wav(각 30초)를 듣고 `답안지.csv`에 정상/고장을 적는다. 크기는 모두 같게 맞췄다.\n"
        "2. `python blind_score.py`를 실행하면 모델 판정과 내 답을 정답과 비교한다.\n\n"
        "- 고장 클립은 실제 고장 녹음이 아니라 정상 녹음에 더미 고장 성분을 섞은 것이다.\n"
        "- 원래 녹음은 becken 정상기(LARCO)이며, 모델은 그 기기의 처음 세탁으로 만든 기준과 비교한다.\n"
        "- 모델 판정은 '정상 범위' 또는 '평소와 다른 소리'다. '평소와 다른 소리'를 '고장'으로 채점한다.\n", encoding="utf-8")
