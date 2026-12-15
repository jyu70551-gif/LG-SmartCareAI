"""문서 07 시각화: (1) 모델별 성능 (2) 새 기종 한 회차 타임라인 (3) E 동작 혼동표."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L  # noqa: E402
import seg_larco_aug2 as G  # noqa: E402
import seg_larco_tcn2 as P  # noqa: E402
from seg_larco_adapt import period  # noqa: E402
from seg_larco_tcn import macro_labels  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
ACT = ["급수", "가열", "회전", "배수", "탈수", "정지"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASE)
    ax.tick_params(colors=INK2, length=0)


# ---------- 데이터 ----------
data = {}
for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
    z = np.load(f)
    data[os.path.basename(f)[:-4]] = macro_labels(z["ph"].astype(int))
ids = sorted(data)
machines = sorted({L.machine(c) for c in ids})


def mean_metric(preds, key):
    return float(np.mean([G.act_metrics(p, data[c])[key] for c, p in preds.items()]))


def load(sub, key):
    return {os.path.basename(f)[:-4]: np.load(f)[key].astype(int) for f in glob.glob(os.path.join(HERE, sub, "*.npz"))}


# E 평가 A 예측 (logits11 디코딩)
EA = {}
for k, m in enumerate(machines):
    tr = [c for c in ids if L.machine(c) != m]
    te = [c for c in ids if L.machine(c) == m]
    mn, mean, trans, st, _, _ = L.stats([data[c] for c in tr])
    g3 = L.grammar_v3(mn, mean, trans, st)
    for c in te:
        z = np.load(os.path.join(HERE, "logits11", f"A{k}_{c}.npz"))
        EA[c] = P.decode((0.5 * (z["T1"].astype(np.float32) + z["U1"].astype(np.float32)), g3, data[c]))["pred"].astype(int)
ens = json.load(open(os.path.join(HERE, "ens_result.json"), encoding="utf-8"))
T0A, T0B = load("pred8A", "T0"), load("pred8", "T0")
rows = {
    "T0 처음 모델": (mean_metric(T0A, "act_acc"), mean_metric(T0B, "act_acc"), mean_metric(T0A, "period_acc"), mean_metric(T0B, "period_acc")),
}
for m, lab in (("T1", "T1 문맥 확장"), ("U1", "U1 특징 비틀기"), ("E", "E 합친 모델(채택)")):
    rows[lab] = (ens["A"][m]["act_acc"], ens["B"][m]["act_acc"], ens["A"][m]["period_acc"], ens["B"][m]["period_acc"])
json.dump(rows, open(os.path.join(HERE, "viz_progress_numbers.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------- 그림 1: 성능 ----------
fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharey=True)
labels = list(rows)
titles = [("동작 정확도 — 처음 보는 기종 (평가 A)", 0), ("동작 정확도 — 학습에 있던 기종 (평가 B)", 1),
          ("큰 기간 정확도 — 처음 보는 기종", 2), ("큰 기간 정확도 — 학습에 있던 기종", 3)]
for ax, (t, j) in zip(axes.flat, titles):
    vals = [rows[l][j] * 100 for l in labels]
    y = np.arange(len(labels))[::-1]
    cols = [BLUE if "채택" in l else BASE for l in labels]
    ax.barh(y, vals, height=0.55, color=cols)
    for yy, v in zip(y, vals):
        ax.text(v + 1, yy, f"{v + 1e-6:.1f}%", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, labels, color=INK)
    ax.set_xlim(0, 105)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(t, loc="left", color=INK, fontsize=10.5)
    style(ax)
fig.suptitle("LARCO 드럼세탁기 265회, 1초 단위 — 동작 6종(급수·가열·회전·배수·탈수·정지), 큰 기간 3종(세탁·헹굼·최종 탈수)",
             x=0.01, ha="left", color=INK2, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(OUT, "larco_progress.png"), dpi=150)

# ---------- 그림 2: 타임라인 (becken 정상, 평가 A, E 정확도 중앙값 회차) ----------
cand = [c for c in EA if c.startswith("wm_becken_")]
sc = {c: G.act_metrics(EA[c], data[c])["act_acc"] for c in cand}
cid = sorted(cand, key=lambda c: sc[c])[len(cand) // 2]
gt = data[cid]
srcs = [("센서 정답", gt), ("T0 처음 모델", T0A[cid]), ("E 채택 모델", EA[cid])]
PH = ["급수", "가열", "세탁", "헹굼", "배수", "탈수", "정지"]
fig, axes = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True)
tmin = np.arange(len(gt)) / 60
for ax, (name, y) in zip(axes, srcs):
    ok = L.P7_TO_ACT[y] == L.P7_TO_ACT[gt]
    for k in range(7):
        for good, col in ((True, BLUE), (False, ORANGE)):
            sel = (y == k) & (ok == good)
            if name == "센서 정답":
                sel = y == k
                col = INK2
            if sel.any():
                r = L.runs(sel.astype(int))
                segs = [(s / 60, (e - s) / 60) for v, s, e in r if v == 1]
                ax.broken_barh(segs, (6 - k - 0.32, 0.64), color=col, lw=0)
            if name == "센서 정답":
                break
    p = period(y)
    for b in np.flatnonzero(np.diff(p)) + 1:
        ax.axvline(b / 60, color=INK, lw=0.8, ls=(0, (3, 3)))
    ax.set_yticks(range(7), PH[::-1], color=INK)
    ax.set_ylim(-0.7, 6.7)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    acc = "" if name == "센서 정답" else f"   동작 정확도 {G.act_metrics(y, gt)['act_acc'] * 100:.0f}%,  큰 기간 정확도 {G.act_metrics(y, gt)['period_acc'] * 100:.0f}%"
    ax.set_title(name + acc, loc="left", color=INK, fontsize=10.5)
    style(ax)
axes[-1].set_xlabel("시간(분)", color=INK2)
from matplotlib.patches import Patch  # noqa: E402
axes[0].legend(handles=[Patch(color=BLUE, label="동작 맞음"), Patch(color=ORANGE, label="동작 틀림"),
                        plt.Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 3)), label="큰 기간 경계(세탁→헹굼→최종 탈수)")],
               loc="upper right", bbox_to_anchor=(1, 1.42), ncol=3, frameon=False, fontsize=9)
fig.suptitle(f"처음 보는 기종(becken) 한 회차: {cid}  — E 동작 정확도가 becken 정상 57회 중 중앙값인 회차",
             x=0.01, ha="left", color=INK2, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(OUT, "larco_timeline_newmachine.png"), dpi=150)

# ---------- 그림 3: E 혼동표 (평가 A) ----------
cm = np.zeros((6, 6))
for c, p in EA.items():
    np.add.at(cm, (L.P7_TO_ACT[data[c]], L.P7_TO_ACT[p]), 1)
cmn = cm / cm.sum(1, keepdims=True)
cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", BLUE, "#0d3a73"])
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
for i in range(6):
    for j in range(6):
        v = cmn[i, j]
        ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=9.5, color="#ffffff" if v > 0.45 else INK)
ax.set_xticks(range(6), ACT, color=INK)
ax.set_yticks(range(6), ACT, color=INK)
ax.set_xlabel("모델 판정", color=INK2)
ax.set_ylabel("센서 정답", color=INK2)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("E, 처음 보는 기종(평가 A) — 행별 %, 초 합산", loc="left", color=INK, fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "larco_confusion_E_A.png"), dpi=150)
print(cid, json.dumps(rows, ensure_ascii=False))
