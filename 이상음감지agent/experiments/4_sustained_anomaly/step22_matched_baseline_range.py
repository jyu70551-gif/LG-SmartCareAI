"""STEP 22. step21 고장기 배수 '범위 밖' 증가가 기준 세탁 구성 차이 때문인지 확인.

두 becken 기기(정상/고장)에 같은 조건의 기준 세탁을 준다: 두 기기 모두에 있는 조건 키(코스|온도|용량) 중
cotton 코스 키마다 가장 이른 세탁 1회 → 기준. 나머지 세탁에서 단계별 범위 밖 비율을 같은 조건 키끼리 비교.
급수 단계(드럼과 무관)에서도 차이가 나면 녹음·시기 요인, 배수에서만 나면 고장과 맞는 방향(증명은 아님).
출력: outputs/step22_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from common import OUT, AUDIO_META
from step19_normal_range import feats, STAGES
from step21_self_baseline_range import CalibModel

if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    meta = pd.read_csv(OUT / "mfcc_windows_meta.csv", encoding="utf-8-sig")
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp); am = am[am.cycle.isin(set(meta.cycle))].set_index("cycle")
    am["key"] = am.program_name + "|" + am.program_heat.astype(str) + "|" + am.target_load.astype(str)
    U = {"정상": "becken_BWM5381IX", "고장": "becken-flt_BWM5381IX"}
    keys = set(am[am.machine == U["정상"]].key) & set(am[am.machine == U["고장"]].key)
    base_keys = sorted(k for k in keys if k.startswith("cotton|"))
    sel = meta.machine.isin(U.values()).values
    X = np.load(OUT / "mfcc_windows.npz")["X"]
    idx = np.where(sel)[0]
    F = np.full((len(meta), 80), np.nan); F[idx] = np.stack([feats(X[i]) for i in idx])
    stage = meta.stage.values
    log(f"공통 기준 조건 {len(base_keys)}개 (cotton, 두 기기 공통 키, 키마다 가장 이른 세탁 1회): {base_keys}")
    res = {}
    for name, m in U.items():
        a = am[am.machine == m].sort_values("t")
        base = set(a[a.key.isin(base_keys)].groupby("key").head(1).index)
        b = (meta.machine == m).values & meta.cycle.isin(base).values
        te = (meta.machine == m).values & ~meta.cycle.isin(base).values & meta.cycle.map(am.key).isin(keys).values
        model = CalibModel().fit_cv(F[b], stage[b], meta.cycle.values[b])
        s = model.score(F[te], stage[te])
        df = pd.DataFrame(dict(cycle=meta.cycle.values[te], stage=stage[te], out=s > 1))
        df["key"] = df.cycle.map(am.key)
        res[name] = df
        log(f"\n[{name}] 기준 세탁 {len(base)}, 평가 세탁 {df.cycle.nunique()} (공통 조건만)")
        log("  범위 밖 비율: " + " / ".join(f"{st} {df[df.stage == st].out.mean() * 100:.1f}%" for st in STAGES))
    log("\n같은 조건 키끼리 비교 (키별 범위 밖 비율, 기준에 쓴 키 포함 — 해당 키의 다른 세탁)")
    for st in STAGES:
        p = pd.DataFrame({n: r[r.stage == st].groupby("key").out.mean() for n, r in res.items()}).dropna()
        w = (p["고장"] > p["정상"]).sum(); l = (p["고장"] < p["정상"]).sum()
        log(f"  {st}: 키 {len(p)}개, 고장>정상 {w} / 고장<정상 {l} / 같음 {len(p) - w - l}; "
            f"중앙값 정상 {p['정상'].median() * 100:.1f}% vs 고장 {p['고장'].median() * 100:.1f}%")
        for grp, sub in [("기준과 같은 코스(cotton)", p[p.index.str.startswith("cotton|")]),
                         ("기준에 없는 코스", p[~p.index.str.startswith("cotton|")])]:
            if len(sub):
                log(f"     {grp}: 키 {len(sub)}, 정상 {sub['정상'].mean() * 100:.1f}% vs 고장 {sub['고장'].mean() * 100:.1f}%, 고장>정상 {(sub['고장'] > sub['정상']).sum()}")
    (OUT / "step22_report.txt").write_text("\n".join(lines), encoding="utf-8")
