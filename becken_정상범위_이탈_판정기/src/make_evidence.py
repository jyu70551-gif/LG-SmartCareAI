"""근거 그림(evidence/)과 파형 그림(waveforms/). 오늘 테스트한 데이터(실내 16℃ becken)만 사용.

evidence/
  E1_noise_floor_by_date.png   회차별 배경소음 바닥 vs 녹음 날짜 (녹음 설정 변경 2023-10-09)
  E2_background_same.png       가장 조용한 5% 구간 스펙트럼: 정상 vs 고장A(같은 설정) vs 고장B
  E3_spin_matched_pairs.png    같은 코스+무게 짝 8쌍: 탈수 단계 165~1171Hz 세기
  E4_control_test.png          녹음 설정 대조 시험 AUC (raw / shape / drain)
waveforms/
  NN_waveform_<조건>_<무게>.png  같은 조건 짝의 단계별 10초 파형 (정상 vs 고장A)
"""
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from common import FEAT_DIR, PHASE_ID, RESULT_DIR, SR, abs_path
from dataset import SETUP_CHANGE, load_index
from make_figures import C, FIG, NAME, plt

EV = FIG / "evidence"
WV = FIG / "waveforms"
MEL_F = librosa.mel_frequencies(130, fmin=0, fmax=SR / 2)[1:-1]
GREY = "#8c8c8c"


def note(fig, text):
    fig.text(0.01, 0.005, text, fontsize=9, color="#666666")


def cycle_stats(idx):
    rows = []
    for _, r in idx.iterrows():
        z = np.load(FEAT_DIR / f"{r.cycle_id}.npz")
        rms, mel, ph = z["rms"], z["mel"].astype(np.float32), z["phase"]
        quiet = rms <= np.percentile(rms, 5)
        spin = ph == PHASE_ID["탈수"]
        band = (MEL_F >= 165) & (MEL_F < 1171)
        rows.append({"cycle_id": r.cycle_id, "label": r.label, "date": pd.Timestamp(r.timestamp),
                     "setup": r["녹음설정"], "cond": r["조건"], "load": r["세탁무게"],
                     "floor": np.percentile(rms, 5), "bg": np.median(mel[quiet], 0),
                     "spin_band": np.median(mel[spin][:, band].mean(1)) if spin.any() else np.nan})
    return pd.DataFrame(rows)


def e1(st):
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for lab in (0, 1):
        s = st[st.label == lab]
        ax.scatter(s.date, s.floor, s=36, color=C[lab], label=f"{NAME[lab]} ({len(s)}회)",
                   edgecolor="white", linewidth=1.5, zorder=3)
    ch = pd.Timestamp(SETUP_CHANGE, tz="UTC")
    ax.axvline(ch, color=GREY, ls="--", lw=1)
    ax.text(ch, ax.get_ylim()[1], "  녹음 설정 변경 2023-10-09", va="top", fontsize=10, color="#191919")
    ax.set_ylabel("배경 소음 바닥 (dB)\n= 회차에서 가장 조용한 5% 초의 소리 크기\n아래로 갈수록 조용하게 녹음됨")
    ax.set_xlabel("녹음 날짜 (2023년, 점 하나 = 세탁 1회)")
    ax.grid(True, color="#eeeeee")
    ax.legend(frameon=False, loc="lower left")
    b = st[st.setup == "B"].floor.median()
    a = st[st.setup == "A"].floor.median()
    ax.set_title(f"E1. 2023-10-09 이후 녹음은 배경 소음 바닥이 {a - b:.1f}dB 낮음 (설정 전 {a:.1f}dB, 후 {b:.1f}dB)",
                 loc="left", fontsize=13, color="#191919")
    note(fig, "실내 16℃ cotton/eco 65회. 정상은 모두 변경 전, 고장 35회 중 25회는 변경 후.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(EV / "E1_noise_floor_by_date.png", dpi=130)
    plt.close(fig)


def e2(st):
    fig, ax = plt.subplots(figsize=(11, 5))
    groups = [("정상", (st.label == 0), C[0], "-"),
              ("고장 A (설정 변경 전)", (st.label == 1) & (st.setup == "A"), C[1], "-"),
              ("고장 B (설정 변경 후)", (st.label == 1) & (st.setup == "B"), C[1], ":")]
    for name, m, col, ls in groups:
        a = np.stack(st[m].bg.values)
        ax.plot(MEL_F, np.median(a, 0), color=col, ls=ls, lw=2, label=f"{name} ({m.sum()}회)")
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500, 1000, 2000, 5000])
    ax.set_xticklabels(["50", "100", "200", "500", "1k", "2k", "5k"])
    ax.set_xlim(40, 5400)
    ax.set_xlabel("주파수 (Hz, 로그 눈금)\n← 낮은 소리 (웅~, 진동)        높은 소리 (쉬~, 삐~) →")
    ax.set_ylabel("배경 소음 세기 (dB, 마이크 미보정 상대값)\n위로 갈수록 큼")
    ax.grid(True, color="#eeeeee")
    ax.legend(frameon=False)
    A = np.stack(st[(st.label == 1) & (st.setup == "A")].bg.values)
    N = np.stack(st[st.label == 0].bg.values)
    d = np.abs(np.median(A, 0) - np.median(N, 0))[(MEL_F > 40)]
    ax.set_title(f"E2. 순수 배경 소음은 정상과 고장 A가 같음 (중앙값 차 {np.median(d):.1f}dB), 고장 B만 다름",
                 loc="left", fontsize=13, color="#191919")
    note(fig, "각 회차에서 가장 조용한 5% 초(세탁기 소리가 거의 없는 구간)의 멜 스펙트럼 중앙값. "
              "방/마이크 조건이 같으면 겹쳐야 함.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(EV / "E2_background_same.png", dpi=130)
    plt.close(fig)


def matched_pairs(st):
    N = st[st.label == 0]
    F = st[(st.label == 1) & (st.setup == "A")]
    pairs = F.merge(N, on=["cond", "load"], suffixes=("_f", "_n"))
    return pairs.sort_values(["cond", "load"]).reset_index(drop=True)


def e3(st):
    p = matched_pairs(st)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(p))
    for i, r in p.iterrows():
        ax.plot([r.spin_band_n, r.spin_band_f], [i, i], color="#cccccc", lw=2, zorder=1)
    ax.scatter(p.spin_band_n, y, s=70, color=C[0], label="정상", zorder=3, edgecolor="white", lw=1.5)
    ax.scatter(p.spin_band_f, y, s=70, color=C[1], label="고장 A", zorder=3, edgecolor="white", lw=1.5)
    for i, r in p.iterrows():
        d = r.spin_band_f - r.spin_band_n
        ax.text(max(r.spin_band_f, r.spin_band_n) + 0.4, i, f"{d:+.1f}dB", va="center", fontsize=10,
                color="#191919")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c} / {int(l)}kg" for c, l in zip(p.cond, p.load)])
    ax.set_ylabel("비교한 짝 (세탁코스_물온도 / 세탁무게)")
    ax.invert_yaxis()
    ax.set_xlabel("탈수(고속 회전) 중 165~1171Hz 중음역 평균 소리 세기 (dB, 마이크 미보정 상대값)\n오른쪽으로 갈수록 큼, 회색 선 길이 = 정상과 고장의 차이")
    ax.grid(True, axis="x", color="#eeeeee")
    ax.legend(frameon=False, loc="upper right")
    n_pos = int((p.spin_band_f > p.spin_band_n).sum())
    med = float(np.median(p.spin_band_f - p.spin_band_n))
    ax.set_title(f"E3. 같은 조건 짝 {len(p)}쌍 중 {n_pos}쌍에서 고장기 탈수음이 더 큼 (중앙값 {med:+.1f}dB)",
                 loc="left", fontsize=13, color="#191919")
    ax.set_xlim(right=ax.get_xlim()[1] + 2.5)
    note(fig, "세탁코스_온도 / 세탁무게가 정확히 같은 정상-고장 짝. 고장은 녹음 설정이 정상과 같은 2023-09-20~10-06 녹음.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(EV / "E3_spin_matched_pairs.png", dpi=130)
    plt.close(fig)
    return p


def e4():
    d = pd.read_csv(RESULT_DIR / "confound_check.csv")
    feat_name = {"raw": "원본", "shape": "모양만 (음량 제거)", "drain": "배수 소리 기준 보정"}
    comps = list(dict.fromkeys(d["비교"]))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    h = 0.26
    for k, f in enumerate(["raw", "shape", "drain"]):
        for i, c in enumerate(comps):
            v = d[(d["특징"] == f) & (d["비교"] == c)]["전체"].iloc[0]
            col = C[0] if f == "drain" else GREY
            alpha = 1.0 if f == "drain" else (0.45 if f == "raw" else 0.75)
            yy = i + (k - 1) * (h + 0.03)
            ax.barh(yy, v - 0.5, left=0.5, height=h, color=col, alpha=alpha,
                    label=feat_name[f] if i == 0 else None)
            ax.text(v + 0.005, yy, f"{v:.2f}", va="center", fontsize=9, color="#191919")
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels(comps, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.06)
    ax.set_xlabel("세탁 회차 단위 AUC (두 그룹 구분 성능)\n1.0 = 완벽히 구분, 0.5 = 구분 못함 (동전 던지기 수준)")
    ax.grid(True, axis="x", color="#eeeeee")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.38), ncol=3)
    ax.set_title("E4. 배수 소리 기준 보정은 녹음 설정 차이를 줄이지만(1.00 → 0.88) 완전히 없애진 못함",
                 loc="left", fontsize=13, color="#191919")
    fig.tight_layout()
    fig.savefig(EV / "E4_control_test.png", dpi=130)
    plt.close(fig)


def longest_run(ph, pid, prefer_last=False):
    m = ph == pid
    change = np.flatnonzero(np.diff(m.astype(int))) + 1
    b = np.concatenate([[0], change, [len(m)]])
    runs = [(a, e) for a, e in zip(b[:-1], b[1:]) if m[a] and e - a >= 12]
    if not runs:
        return None
    if prefer_last:
        return runs[-1]
    return max(runs, key=lambda t: t[1] - t[0])


def clip(audio_path, start_sec):
    y, _ = sf.read(audio_path, start=int(start_sec * SR), frames=10 * SR, dtype="float32")
    return y


def waveforms(pairs, idx):
    ap = idx.set_index("cycle_id").audio_path.map(abs_path)
    phases = [("급수", False), ("세탁", False), ("배수", False), ("탈수", True)]
    t = np.arange(10 * SR) / SR
    for n, r in pairs.iterrows():
        fig, axes = plt.subplots(len(phases), 2, figsize=(14, 10), sharex=True)
        for row, (p, last) in enumerate(phases):
            ys = []
            for col, cid in enumerate([r.cycle_id_n, r.cycle_id_f]):
                ph = np.load(FEAT_DIR / f"{cid}.npz")["phase"]
                run = longest_run(ph, PHASE_ID[p], prefer_last=last)
                if run is None:
                    ys.append(None)
                    continue
                s = (run[0] + run[1]) // 2 - 5 if not last else max(run[0], run[1] - 15)
                ys.append(clip(ap[cid], s))
            lim = max(np.abs(y).max() for y in ys if y is not None) * 1.05
            for col, y in enumerate(ys):
                ax = axes[row, col]
                lab = col  # 0 정상, 1 고장
                if y is None:
                    ax.text(0.5, 0.5, "해당 단계 없음", transform=ax.transAxes, ha="center", color="#666666")
                else:
                    rms = 10 * np.log10(np.mean(y ** 2) + 1e-12)
                    ax.plot(t[:len(y)], y, color=C[lab], lw=0.4)
                    ax.set_title(f"{NAME[lab]} · {p}  (RMS {rms:.1f} dB)", loc="left", fontsize=11,
                                 color="#191919")
                ax.set_ylim(-lim, lim)
                ax.grid(True, color="#eeeeee")
                if col == 0:
                    ax.set_ylabel("진폭 (마이크 신호)\n±1 = 녹음 최대 범위")
        for ax in axes[-1]:
            ax.set_xlabel("시간 (초, 해당 단계에서 잘라낸 10초)")
        fig.suptitle(f"{r.cond} / {int(r.load)}kg: 정상기 vs 고장기 단계별 10초 파형 (같은 녹음 설정, 행마다 y축 동일)",
                     x=0.01, ha="left", fontsize=13, color="#191919")
        note(fig, "탈수는 마지막 탈수 구간의 끝 15~5초 전(최고 회전), 나머지는 해당 단계 가장 긴 구간의 가운데 10초.")
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        fname = f"{n + 1:02d}_waveform_{r.cond}_{int(r.load)}kg.png"
        fig.savefig(WV / fname, dpi=110)
        plt.close(fig)
        print("saved", WV / fname, flush=True)


def main():
    EV.mkdir(parents=True, exist_ok=True)
    WV.mkdir(parents=True, exist_ok=True)
    idx = load_index("주평가")
    st = cycle_stats(idx)
    e1(st)
    e2(st)
    pairs = e3(st)
    e4()
    print("evidence done")
    waveforms(pairs, idx)


if __name__ == "__main__":
    main()
