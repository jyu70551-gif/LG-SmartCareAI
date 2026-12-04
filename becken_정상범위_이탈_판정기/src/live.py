"""아두이노 + 노트북으로 판정기 돌리기.

아두이노(arduino/piezo_stream/piezo_stream.ino)가 피에조 센서 값을 11,025Hz 10비트로 읽어
USB 시리얼로 보내면, 노트북이 10초마다 '이 단계의 정상 소리와 다른가'를 판정한다.

사용법 (src/ 폴더에서)
  python live.py fit-larco [--groups 3]            LARCO 정상 30회로 판정기 만들기 (처음 한 번)
                                                   --groups 3: 급수/세탁/탈수 3단계, --groups 1: 단계 구분 없음 (SmartCare 서버용)
  python live.py sim <cycle_id 또는 wav/flac> [--bit10]
                                                   아두이노 없이 녹음 파일을 아두이노처럼 흘려 넣어 시험
  python live.py ports                             연결된 시리얼 포트 목록
  python live.py record --port COM3 --out ../recordings/normal
                                                   우리 장치로 정상 세탁 녹음 (wav + 단계 기록)
  python live.py fit-own --rec ../recordings/normal
                                                   그 녹음(5회 이상)으로 판정기 다시 만들기
  python live.py live --port COM3 [--model ../outputs/model/detector_own.pkl]
                                                   실시간 판정

판정 파이프라인 (sim, live): 1) k-NN 이상 -> 2) 생활 소음 판별(딥러닝) -> 3) 카운트 -> 4) 반복 시 알림
  2) 는 outputs/model/noise_crnn.pt 가 있으면 켜짐 (python noise_gate.py prepare / train). --no-gate 로 끔
  4) 는 세탁 기록 파일(--history)에 쌓아, 최근 3번 중 2번 같은 단계에서 경보가 나면 '고장 의심 (반복)'
  자세한 규칙: pipeline.py

실행 중 단계 바꾸기 (record, live): 키보드 숫자
  1 급수  2 가열  3 세탁  4 헹굼  5 배수  6 탈수  0 정지(판정 안 함)   q 끝내기
  (나중에 팀의 '운전 단계 추정' 결과가 나오면 키보드 대신 그 값을 넣으면 된다)

시리얼 형식 (아두이노 -> 노트북, 1,000,000 baud)
  샘플 1개 = 2바이트: [0x80 | 위 3비트] [아래 7비트]   (값 0~1023)
  버튼: 0xF0 = 녹음 시작, 0xF1 = 녹음 끝
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import FEAT_DIR, OUT, PHASES, SR, abs_path
from pipeline import LivePipeline, WashHistory
from realtime import MODEL_DIR, Judge, fit_larco, fit_recordings, larco_model_path

BAUD = 1_000_000
START, STOP = 0xF0, 0xF1
KEYS = {"1": "급수", "2": "가열", "3": "세탁", "4": "헹굼", "5": "배수", "6": "탈수", "0": "정지"}
LOG_DIR = OUT / "live"


# ---------------------------------------------------------------- 시리얼 받기
class SerialParser:
    """바이트 -> 10비트 값. 위 바이트(최상위 비트 1)와 아래 바이트(최상위 비트 0)로 짝을 맞춘다."""

    def __init__(self):
        self.hi = None

    def feed(self, data):
        """반환: (샘플 배열 float -1~1, 이벤트 목록 [(샘플 위치, 'start'|'stop')])"""
        vals, events = [], []
        for b in data:
            if b == START or b == STOP:
                events.append((len(vals), "start" if b == START else "stop"))
                self.hi = None
            elif b & 0x80:
                self.hi = b & 0x07
            elif self.hi is not None:
                vals.append((self.hi << 7) | b)
                self.hi = None
        y = (np.asarray(vals, np.float32) - 511.5) / 511.5
        return y, events


def open_serial(port):
    try:
        import serial
    except ImportError:
        sys.exit("pyserial 이 없습니다:  pip install pyserial")
    ser = serial.Serial(port, BAUD, timeout=0.05)
    if hasattr(ser, "set_buffer_size"):          # Windows: 받는 버퍼를 크게 (끊김 방지)
        ser.set_buffer_size(rx_size=1 << 20)
    time.sleep(2.0)                              # 우노는 포트를 열면 재시작한다
    ser.reset_input_buffer()
    return ser


def read_key():
    """눌린 키 하나 (없으면 None). Windows 콘솔용."""
    try:
        import msvcrt
    except ImportError:
        return None
    if msvcrt.kbhit():
        return msvcrt.getwch()
    return None


def show(r):
    mark = "!! 경보 시작" if r["alarm_start"] else ("!! 경보 중" if r["alarm"] else r.get("stage", ""))
    if r.get("held"):
        mark += f" (소음 확률 {r['noise_prob']:.2f})"
    m, s = divmod(int(r["t_sec"]), 60)
    if r["ratio"] is None:                       # 무음: 판정하지 않음
        print(f"[{m:3d}:{s:02d}] {r['phase']:<2}  무음 (크기 {r.get('level_db')} dB, 판정 안 함)", flush=True)
        return
    bar = "#" * min(40, int(r["ratio"] * 20))
    beep = "  (861Hz 삐)" if r.get("tone_flag") else ""
    print(f"[{m:3d}:{s:02d}] {r['phase']:<2}  기준 대비 {r['ratio']:5.2f}배 {bar:<40} {mark}{beep}", flush=True)


def make_pipeline(a, judge):
    """1) k-NN -> 2) 생활 소음 판별 -> 3) 카운트 -> 4) 반복 알림. 소음 판별기 파일이 없거나 --no-gate 면 2) 생략."""
    from noise_gate import MODEL_PATH
    gate = None
    if not getattr(a, "no_gate", False):
        if MODEL_PATH.exists():
            from noise_gate import NoiseGate
            gate = NoiseGate()
        else:
            print(f"주의: 생활 소음 판별기({MODEL_PATH.name})가 없어 2) 단계를 건너뜁니다. python noise_gate.py train")
    hist = WashHistory(a.history) if getattr(a, "history", None) else None
    if not judge.model.get("shape_phases"):
        print("주의: 이 판정기에는 (가) 크기 변화 검사가 없어요. fit-larco / fit-own 으로 다시 만들면 들어갑니다.")
    print(f"파이프라인: 1) k-NN{' + (가)' if judge.model.get('shape_phases') else ''}"
          f" -> 2) 소음 판별 {'켜짐' if gate else '꺼짐'} -> 3) 카운트 -> 4) 반복 알림 "
          f"{'(기록: ' + str(hist.path) + ')' if hist else '(기록 없음: --history 로 켜기)'}")
    return LivePipeline(judge, gate, hist)


def show_summary(summ, path=None):
    """세탁 1회 요약 (결과 통합으로 넘길 형식). path 가 있으면 JSON 으로 저장."""
    print()
    print("=== 세탁 요약:", summ["level"])
    print(json.dumps(summ, ensure_ascii=False, indent=2))
    if path:
        Path(path).write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"요약 저장: {path}")
    return summ


# ---------------------------------------------------------------- 모드
def cmd_ports(_):
    try:
        from serial.tools import list_ports
    except ImportError:
        sys.exit("pyserial 이 없습니다:  pip install pyserial")
    for p in list_ports.comports():
        print(f"{p.device}\t{p.description}")


def cmd_sim(a):
    """녹음 파일을 아두이노처럼 1초 단위 조각으로 흘려 넣는다. 단계는 LARCO 센서 라벨(있으면)."""
    import soundfile as sf
    src = a.source
    phase_sec = None
    if Path(src).suffix.lower() in (".wav", ".flac"):
        path = Path(src)
    else:                                        # LARCO cycle_id
        idx = pd.read_csv(OUT / "index" / "becken_cycles.csv")
        row = idx[idx.cycle_id == src]
        if row.empty:
            sys.exit(f"cycle_id 를 찾지 못했어요: {src}")
        path = Path(abs_path(row.audio_path.iloc[0]))
        phase_sec = np.array(PHASES, dtype=object)[np.load(FEAT_DIR / f"{src}.npz")["phase"]]
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        sys.exit(f"표본율이 {sr}Hz 입니다. {SR}Hz 녹음만 시험할 수 있어요.")
    if a.bit10:                                  # 아두이노 10비트 ADC처럼 1,024칸으로 자르기
        # 증폭: 가장 큰 소리(99.99%)가 입력 범위의 90%가 되게 (팀 tools/device_sim.py 와 같은 가정)
        g = a.gain or 0.9 / max(np.percentile(np.abs(y), 99.99), 1e-6)
        y = (np.clip(np.round((y * g + 1) * 511.5), 0, 1023) - 511.5) / 511.5 / g
        print(f"10비트 모의: 증폭 x{g:.1f}")
    judge = Judge(a.model)
    print(f"판정기: {judge.model['source']}  /  소리: {path.name}" + ("  (10비트)" if a.bit10 else ""))
    live = make_pipeline(a, judge)
    rows = []
    for s in range(0, len(y) // SR):
        ph = phase_sec[min(s, len(phase_sec) - 1)] if phase_sec is not None else a.phase
        for r in live.push(y[s * SR:(s + 1) * SR], ph):
            rows.append(r)
            if a.verbose or r["alarm_start"]:
                show(r)
    df = pd.DataFrame(rows)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG_DIR / f"sim_{path.stem}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    starts = df[df.alarm_start]
    print(f"\n10초 판정 {len(df)}개, 기준 초과 {int(df.exceed.sum())}개, 경보 {len(starts)}번", end="")
    print(f", 첫 경보 {starts.t_sec.iloc[0] / 60:.1f}분 ({starts.phase.iloc[0]})" if len(starts) else "")
    print("단계별 기준 초과 비율:", (df.groupby("phase").exceed.mean() * 100).round(1).to_dict())
    if "held" in df:
        print("단계별 결과 개수:", df.stage.value_counts().to_dict())
    print(f"저장: {out}")
    show_summary(live.end_wash(wash_id=path.stem), out.with_suffix(".json"))


def _stream(a, on_samples, on_event, on_key=None):
    """시리얼을 계속 읽으며 샘플·버튼·키보드를 처리하는 공통 반복문."""
    ser = open_serial(a.port)
    parser = SerialParser()
    phase = a.phase
    print(f"{a.port} 연결됨. 단계: {phase}   (1급수 2가열 3세탁 4헹굼 5배수 6탈수 0정지, q 끝)")
    n, t0 = 0, time.time()
    try:
        while True:
            data = ser.read(ser.in_waiting or 1)
            if data:
                y, events = parser.feed(data)
                pos = 0
                for at, ev in events:
                    if at > pos:
                        on_samples(y[pos:at], phase)
                    pos = at
                    on_event(ev)
                if pos < len(y):
                    on_samples(y[pos:], phase)
                n += len(y)
            k = read_key()
            if k == "q":
                break
            if k in KEYS:
                phase = KEYS[k]
                print(f"--- 단계: {phase}", flush=True)
                if on_key:
                    on_key(phase)
            if time.time() - t0 >= 10:                   # 표본율 확인
                rate = n / (time.time() - t0)
                if n and abs(rate - SR) > SR * 0.02:
                    print(f"주의: 초당 {rate:.0f}개 받는 중 (기대값 {SR}). 아두이노 설정을 확인하세요.")
                n, t0 = 0, time.time()
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()


def cmd_live(a):
    judge = Judge(a.model)
    print(f"판정기: {judge.model['source']}")
    if "LARCO" in judge.model["source"]:
        print("주의: LARCO 판정기는 LARCO 녹음 장비 기준이에요. 우리 아두이노 소리는 크기·음색이 달라서\n"
              "      정상인데도 '기준 초과'가 많이 나올 수 있어요. 실제 세탁기 시험은 record -> fit-own 으로\n"
              "      만든 판정기를 쓰세요. (LARCO 판정기로는 연결·흐름 확인만)")
    live = make_pipeline(a, judge)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"live_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    rows, wash = [], []

    def on_samples(y, phase):
        for r in live.push(y, phase):
            rows.append(r)
            wash.append(r)
            show(r)

    def on_event(ev):
        if ev == "start":
            live.reset()
            wash.clear()
            print("=== 버튼: 세탁 시작 (판정 초기화)")
        else:
            print("=== 버튼: 세탁 끝")
            show_summary(live.end_wash(), LOG_DIR / f"wash_{time.strftime('%Y%m%d_%H%M%S')}.json")
            live.reset()
            wash.clear()

    _stream(a, on_samples, on_event)
    if wash:
        show_summary(live.end_wash(), LOG_DIR / f"wash_{time.strftime('%Y%m%d_%H%M%S')}.json")
    if rows:
        pd.DataFrame(rows).to_csv(log_path, index=False, encoding="utf-8-sig")
        print(f"판정 기록 저장: {log_path}")


def cmd_record(a):
    """우리 장치로 정상 세탁 녹음: 버튼 시작~끝 = wav 1개 + 단계 기록 _phase.csv."""
    import soundfile as sf
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    st = {"on": a.no_button, "chunks": [], "n": 0, "phases": [], "name": None}

    def begin():
        st.update(on=True, chunks=[], n=0, name=time.strftime("normal_%Y%m%d_%H%M%S"))
        st["phases"] = [(0, cur["phase"])]
        print(f"=== 녹음 시작: {st['name']}")

    def finish():
        if not st["chunks"]:
            return
        y = np.concatenate(st["chunks"])
        sf.write(out / f"{st['name']}.wav", y, SR, subtype="PCM_16")
        pd.DataFrame(st["phases"], columns=["start_sec", "phase"]).to_csv(
            out / f"{st['name']}_phase.csv", index=False, encoding="utf-8-sig")
        print(f"=== 저장: {st['name']}.wav ({len(y) / SR / 60:.1f}분)")
        st.update(on=False, chunks=[])

    cur = {"phase": a.phase}

    def on_samples(y, phase):
        if st["on"]:
            st["chunks"].append(y.copy())
            st["n"] += len(y)

    def on_event(ev):
        if ev == "start":
            finish()
            begin()
        else:
            finish()

    def on_key(phase):
        cur["phase"] = phase
        if st["on"]:
            st["phases"].append((st["n"] // SR, phase))

    if a.no_button:
        begin()
    _stream(a, on_samples, on_event, on_key)
    finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit-larco")
    p.add_argument("--groups", default="6", choices=["6", "3", "1"], help="6단계, 3단계(급수/세탁/탈수), 1(단계 구분 없음)")
    p = sub.add_parser("fit-own")
    p.add_argument("--groups", default="6", choices=["6", "3", "1"])
    p.add_argument("--rec", required=True, help="record 로 저장한 정상 녹음 폴더")
    p.add_argument("--out", default=str(MODEL_DIR / "detector_own.pkl"))
    sub.add_parser("ports")
    p = sub.add_parser("sim")
    p.add_argument("source", help="LARCO cycle_id 또는 11,025Hz wav/flac 파일")
    p.add_argument("--model", help="판정기 파일 (없으면 LARCO 판정기)")
    p.add_argument("--groups", default="6", choices=["6", "3", "1"], help="--model 이 없을 때 쓸 LARCO 판정기 단계 수")
    p.add_argument("--bit10", action="store_true", help="아두이노 10비트 ADC처럼 바꿔서 시험")
    p.add_argument("--gain", type=float, help="--bit10 증폭 배수 (없으면 자동: 큰 소리가 범위의 90%%)")
    p.add_argument("--phase", default="탈수", choices=list(KEYS.values()), help="파일에 단계 기록이 없을 때 쓸 단계")
    p.add_argument("-v", "--verbose", action="store_true", help="10초 판정을 모두 출력")
    p.add_argument("--no-gate", action="store_true", help="2) 생활 소음 판별 끄기")
    p.add_argument("--history", default=str(LOG_DIR / "history_sim.json"),
                   help="4) 반복 알림용 세탁 기록 파일 (여러 번 sim 하면 쌓임)")
    for name in ("live", "record"):
        p = sub.add_parser(name)
        p.add_argument("--port", required=True, help="예: COM3 (python live.py ports 로 확인)")
        p.add_argument("--phase", default="급수", choices=list(KEYS.values()), help="시작 단계")
        if name == "live":
            p.add_argument("--model", help="판정기 파일 (없으면 LARCO 판정기)")
            p.add_argument("--groups", default="6", choices=["6", "3", "1"])
            p.add_argument("--no-gate", action="store_true", help="2) 생활 소음 판별 끄기")
            p.add_argument("--history", default=str(LOG_DIR / "history.json"), help="4) 반복 알림용 세탁 기록 파일")
        else:
            p.add_argument("--out", default=str(OUT.parent / "recordings" / "normal"))
            p.add_argument("--no-button", action="store_true", help="버튼 없이 바로 녹음 시작")
    a = ap.parse_args()

    if a.cmd in ("sim", "live"):
        a.model = a.model or str(larco_model_path(a.groups))
    if a.cmd in ("sim", "live") and not Path(a.model).exists():
        sys.exit(f"판정기 파일이 없어요: {a.model}\n먼저  python live.py fit-larco  (또는 fit-own) 를 실행하세요.")
    {"fit-larco": lambda x: fit_larco(x.groups), "fit-own": lambda x: fit_recordings(x.rec, x.out, x.groups),
     "ports": cmd_ports, "sim": cmd_sim, "live": cmd_live, "record": cmd_record}[a.cmd](a)


if __name__ == "__main__":
    main()
