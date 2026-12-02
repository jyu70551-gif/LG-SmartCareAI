"""시연 초안: '이상음 2회 누적(주의)' 상태를 미리 만들어 두고, 시연에서 1회 더 넣어 '고장 의심 → 점검 권장'을 보여준다.

  python tools/demo.py prepare            기준(정상 세탁 7회) + 이상음 세탁 2회 → 주의 상태를 만들어 저장
  python tools/demo.py show               저장 상태에 시연용 이상음 1회를 넣어 판정 (3회째 → 고장 의심)
  python tools/demo.py show --wav 파일     실제 녹음 파일(아무 표본율, 모노/스테레오)로 판정. 단계는 단계 구분 CNN이 정한다
  python tools/demo.py reset              리허설 뒤 '2회 누적' 상태로 되돌림 (고장 의심은 한 번만 뜨므로)

초안 단계에서는 LARCO 정상기(becken) 녹음을 쓰고, 이상음은 합성 배수펌프 막힘 소리(0 dB)를 배수 구간에 섞어 만든다.
실제 시연에서는 같은 아두이노·피에조·부착 위치로 녹음한 정상 세탁 7회로 기준을 만들어야 한다(prepare를 그 녹음으로 바꿀 예정).
화면 문구, LLM에 넘길 판정 결과(JSON), 검사를 통과한 사용자 안내문(soundcare/llm_guard.py)을 출력한다.
기본은 고정 문구. SOUNDCARE_LLM=claude 이면 Claude를 부르고, 응답이 검사에 걸리면 한 번 다시 요청한 뒤 고정 문구로 바꾼다.
저장: outputs/demo/state.pkl(현재), state_prepared.pkl(2회 누적 원본), live_sample.npz(시연용 이상음)
"""
import sys, os, json, pickle, copy, shutil, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf, librosa
from soundcare.config import OUT, CACHE, SR, AUDIO_META, DENSE_DIR, STAGES, REPEAT_LAST
from soundcare.features import load_cached, window_feats
from soundcare.level import load_level, window_level
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus
from soundcare.llm_guard import explain, claude_llm
_argv, sys.argv = sys.argv, sys.argv[:1]      # 아래 도구들은 import 때 명령행 숫자를 읽으므로 잠시 비움
from onset_eval import mixed_wash
sys.argv = _argv

D = OUT / "demo"
MACHINE, FAULT, KIND, SNR = "becken_BWM5381IX", "S3_pump", "drain", 0
KOR = "배수펌프 막힘(합성)"


def washes():
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    return am, sorted([c for c in am[am.machine == MACHINE].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])


def screen(r, n):
    """사용자 화면 문구 + LLM에 넘길 판정 결과."""
    ev = [dict(단계=s, 시작초=int(a), 끝초=int(b)) for a, b, s in r["sound_events"]]
    lv = [dict(단계=s, 평소보다_dB=d) for s, d in r["level_events"]]
    print(f"\n[{n}번째 세탁] 판정: {r['verdict']}")
    for e in ev:
        print(f"  - 평소와 다른 소리: {e['단계']} {e['시작초']}~{e['끝초']}초 ({e['끝초'] - e['시작초']}초 지속)")
    for a in r["alerts"]:
        print(f"  ★ {a}")
    if r.get("question"):
        print(f"  ? {r['question']}")
    return dict(세탁_번호=n, 판정=r["verdict"], 평소와_다른_소리=ev, 평소보다_큰_소리=lv, 안내=r["alerts"], 확인_질문=r.get("question"),
                반복=r.get("repeat", {}), 지시="판정 결과만 쉬운 말로 설명. 고장 확률·고장 종류·부품은 말하지 말 것. 점검 권장 여부는 '안내' 그대로.")


def add(mon, c, t, F, S, st, L):
    r = mon.add_wash(c, t, F, S, st, np.array([]), L)
    r["repeat"] = {k: f"최근 {REPEAT_LAST}회 중 {len(mon.rep.recent(k))}회" for k in ["지속 이상음", "평소보다 큰 소리"]}
    return r


def prepare():
    D.mkdir(parents=True, exist_ok=True)
    am, order = washes(); pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv")
    mon = WasherMonitor(safety=True); n = 0
    print(f"기준 수집: {MACHINE} 정상 세탁 7회")
    for c in order[:7]:
        F, S, st = load_cached(c); n += 1; add(mon, c, am.loc[c, "t"], F, S, st, load_level(c))
    got, live, rng = 0, None, np.random.default_rng(0)
    for c in order[7:]:
        F, S, st, L = mixed_wash(c, FAULT, KIND, SNR, seg, pl, rng)
        trial = copy.deepcopy(mon); r = add(trial, c, am.loc[c, "t"], F, S, st, L)
        if not r["sound_events"]:
            continue                                  # 이 세탁에서는 안 잡힘 → 다른 세탁으로
        if got < 2:
            mon = trial; got += 1; n += 1
            print(f"이상음 세탁 {got}회째 넣음 ({KOR})"); screen(r, n)
        else:
            if "고장 의심" in " ".join(r["alerts"]):
                live = (c, F, S, st, L); break
    with open(D / "state.pkl", "wb") as f:
        pickle.dump(dict(mon=mon, n=n), f)
    shutil.copy(D / "state.pkl", D / "state_prepared.pkl")
    if live:
        np.savez(D / "live_sample.npz", cycle=live[0], F=live[1], S=live[2], st=live[3], L=live[4])
    print(f"\n저장: {D / 'state_prepared.pkl'} (2회 누적, 주의 상태)" + (f", 시연용 이상음 {live[0]}" if live else " — 시연용 이상음을 못 찾음"))


def show(wav=None):
    with open(D / "state.pkl", "rb") as f:
        s = pickle.load(f)
    mon, n = s["mon"], s["n"] + 1
    if wav:
        from soundcare.stage import StageClassifier
        y, sr = sf.read(wav, dtype="float32", always_2d=True); y = y.mean(1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        F, S = window_feats(y); st = StageClassifier().predict(y)[:len(F)]; F, S = F[:len(st)], S[:len(st)]
        L = window_level(y, S); cid, t = Path(wav).stem, pd.Timestamp.now()
        print(f"녹음 {wav}: {len(y) / SR:.0f}초, 단계 " + ", ".join(f"{STAGES[k]} {int((st == k).sum()) * 3}초" for k in range(3)))
    else:
        z = np.load(D / "live_sample.npz"); F, S, st, L = z["F"], z["S"], z["st"], z["L"]
        cid, t = f"live_{z['cycle']}", pd.Timestamp.now()
        print(f"시연용 이상음 세탁 ({KOR}, 원본 {z['cycle']})")
    r = add(mon, cid, t, F, S, st, L)
    out = screen(r, n)
    print("\nLLM에 넘길 판정 결과(JSON):")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    llm = claude_llm() if os.environ.get("SOUNDCARE_LLM") == "claude" else None
    text, src, bad = explain(out, llm)
    print(f"\n사용자 안내문 ({'LLM, 검사 통과' if src == 'llm' else '고정 문구'}{', 막힌 이유: ' + ', '.join(bad) if bad else ''}):\n  {text}")
    with open(D / "state.pkl", "wb") as f:
        pickle.dump(dict(mon=mon, n=n), f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prepare", "show", "reset"]); ap.add_argument("--wav")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "show":
        show(a.wav)
    else:
        shutil.copy(D / "state_prepared.pkl", D / "state.pkl"); print("2회 누적 상태로 되돌림")
