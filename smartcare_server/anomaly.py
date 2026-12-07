"""정상 범위 이탈(이상음) 판정: becken_정상범위_이탈_판정기 의 becken k-NN 파이프라인을 서버에 붙인다.

  10초 PCM16 16kHz -> 11,025Hz 로 바꿈 -> becken_정상범위_이탈_판정기/src/pipeline.LivePipeline
      1) k-NN (단계 구분 없는 판정기, 정상 30회) 이상 후보   (가) 전체 크기만 바뀌면 '크기만 변함'
      2) 생활 소음 판별 CRNN: 이상 후보에 생활 소음이 섞였으면 '보류'
      3) 카운트 2번 연속 -> 이번 세탁 경보
      4) 세탁이 끝나면(연결 종료) 최근 세탁 3번 중 2번 경보 -> '고장 의심 (반복)'
  정상에서 가장 조용한 조각보다 6dB 더 조용하면 '무음' (판정 안 함).

단계 CNN(stage_detector)의 결과는 쓰지 않는다: becken 녹음에서 센서 단계와 54%만 일치했고,
단계 구분 없는 판정기가 3단계 판정기보다 오탐이 적었다 (정상 교차검증 1.1% vs 3.3%, 25℃ 정상 0% vs 8.7%).

판정 결과는 소리를 넣은 다음 10초 조각에서 나온다 (1초 특징 계산에 다음 소리 2,048개가 필요). 연결이 끝나면 flush() 로 마지막 조각을 마저 판정한다.

아래 AnomalyNotifier는 과거 실시간 알림 실험의 호환 코드다. 현재 서버는 사용하지 않는다.
서버는 record_history=False로 요약하고, 명시적인 종료 때 DB의 기기별 완료 이력으로 알림을 만든다.
과거 알림 규칙 (AnomalyNotifier, 세션마다)
  combined  같은 10초 조각에서 이벤트 모델이 이상 소리(정상 동작음 제외)를 냈고 k-NN 도 그 조각을 카운트함 -> 두 증상을 합친 별도 알림.
            소리 종류마다 세션당 한 번.
  anomaly   k-NN 경보 시작(2번 연속) + 아직 k-NN 내용을 알린 적 없음 -> 세션당 한 번.
  repeat    세탁 종료 시 '고장 의심 (반복)' 이고 이번 세탁에도 경보가 있었음. 깨끗한 세탁은 등급만 유지하고 다시 알리지 않는다.
"""
import hashlib
import importlib
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger('smartcare')
HERE = Path(__file__).resolve().parent
AGENT = HERE.parent / 'becken_정상범위_이탈_판정기'
DEFAULTS = {
    'ANOMALY_SRC': AGENT / 'src',
    'ANOMALY_MODEL': AGENT / 'outputs' / 'model' / 'detector_동일설정_raw_1단계.pkl',
    'NOISE_GATE_MODEL': AGENT / 'outputs' / 'model' / 'noise_crnn.pt',
    'ANOMALY_HISTORY': HERE / 'data' / 'anomaly_history.json',
}
PHASE = '전체'              # 단계 구분 없는 판정기의 단계 이름
SERVER_SR, AGENT_SR = 16000, 11025


def setting(name):
    return Path(os.getenv(name) or DEFAULTS[name])


def min_windows():
    """세탁 기록(반복 판단)에 남길 최소 길이. 짧은 시연·검증 입력은 세탁 1회로 세지 않는다 (기본 30조각 = 5분)."""
    return int(os.getenv('ANOMALY_MIN_WINDOWS', '30'))


def _import_agent(src):
    """becken_정상범위_이탈_판정기/src 모듈을 불러온다. 서버의 detector.py 와 이름이 같은 agent 의 detector.py 는
    agent 모듈들이 불러온 뒤 'becken_detector' 로 옮겨 서버 쪽 import 와 섞이지 않게 한다."""
    saved = sys.modules.pop('detector', None)
    sys.path.insert(0, str(src))
    try:
        mods = [importlib.import_module(m) for m in ('realtime', 'pipeline', 'noise_gate')]
    finally:
        sys.path.remove(str(src))
        ours = sys.modules.pop('detector', None)
        if ours is not None:
            sys.modules['becken_detector'] = ours
        if saved is not None:
            sys.modules['detector'] = saved
    return mods


def to_agent_audio(pcm):
    """PCM16 16kHz -> float32 11,025Hz (판정기를 학습한 녹음과 같은 표본 주파수)."""
    from scipy.signal import resample_poly
    y = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
    return resample_poly(y, 441, 640).astype(np.float32)


class AnomalyDetector:
    """판정기·생활 소음 판별기를 한 번 불러 두고, 연결(세탁)마다 session() 을 만든다."""

    def __init__(self):
        realtime, pipeline, noise_gate = _import_agent(setting('ANOMALY_SRC'))
        self.pipeline_mod = pipeline
        self.n_fft = realtime.N_FFT
        model_path = setting('ANOMALY_MODEL')
        self.judge = realtime.Judge(model_path)
        if PHASE not in self.judge.model['phases']:
            raise ValueError('이상음 판정기는 단계 구분 없는 판정기여야 합니다 (python live.py fit-larco --groups 1)')
        gate_path = setting('NOISE_GATE_MODEL')
        self.gate = noise_gate.NoiseGate(gate_path) if gate_path.is_file() else None
        if self.gate is None:
            log.warning('Noise gate model not found (%s); household noise will not be held', gate_path)
        self._history = None  # Server history is in PostgreSQL; load legacy JSON only for standalone callers.
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()[:10]
        self.version = f"becken-knn-pooled-{digest}{'+noise-gate' if self.gate else ''}"

    def session(self):
        return AnomalySession(self)

    @property
    def history(self):
        if self._history is None:
            self._history = self.pipeline_mod.WashHistory(setting('ANOMALY_HISTORY'))
        return self._history


class AnomalySession:
    def __init__(self, detector):
        self.detector = detector
        self.pipe = detector.pipeline_mod.LivePipeline(detector.judge, detector.gate, None)
        self.notifier = AnomalyNotifier()

    def push(self, pcm):
        """10초 PCM -> 지금까지 끝난 판정 결과들 (보통 직전 10초 조각 하나)."""
        return [clean(r) for r in self.pipe.push(to_agent_audio(pcm), PHASE)]

    def flush(self):
        """연결 종료: 마지막 1초 특징 계산에 필요한 뒷부분을 0으로 채워 마지막 조각을 판정한다."""
        return [clean(r) for r in self.pipe.push(np.zeros(self.detector.n_fft + 1, np.float32), PHASE)]

    def end(self, wash_id, record_history=True):
        """세탁 1회 요약 + 반복 판단. 충분히 긴 세션만 세탁 기록에 남긴다."""
        results = self.pipe.results
        recorded = record_history and len(results) >= min_windows()
        hist = self.detector.history if recorded else None
        summary = self.detector.pipeline_mod.summarize_pipeline(results, hist)
        summary = json.loads(json.dumps(summary, default=float))
        summary.update(recorded_in_history=recorded, min_windows=min_windows(), model_version=self.detector.version)
        if recorded:
            hist.add({'wash_id': wash_id, 'alarm_phases': summary['alarm_phases'], 'level': summary['level']})
        return summary


def clean(r):
    """판정 결과를 JSON 으로 보낼 수 있는 기본 자료형으로."""
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}


class AnomalyNotifier:
    """세션 안의 알림 규칙 (모듈 설명 참고)."""

    def __init__(self):
        self.knn_notified = False
        self.combined_labels = set()

    def decide(self, result, abnormal_labels):
        if result['counted'] and abnormal_labels:
            new = [label for label in dict.fromkeys(abnormal_labels) if label not in self.combined_labels]
            if new:
                self.combined_labels.update(new)
                self.knn_notified = True
                return 'combined', new
        if result['alarm_start'] and not self.knn_notified:
            self.knn_notified = True
            return 'anomaly', []
        return None, []


# ---------------------------------------------------------------- 알림 문구 (규칙 기반: 고장을 확정하지 않는다)
def anomaly_message(result):
    return dict(
        title='평소와 다른 세탁기 소리',
        message=('세탁기 소리가 평소 정상 범위를 벗어난 구간이 이어졌어요 '
                 f'(정상 허용선의 {result["ratio"]:.2f}배, 생활 소음은 빼고 셌어요).\n\n지금 할 일\n'
                 '① 세탁물 쏠림, 본체에 닿은 물건처럼 겉으로 보이는 원인이 있는지 확인해 주세요.\n'
                 '② 다음 세탁에서도 반복되면 점검이 필요하다고 다시 알려 드릴게요.'),
        source='rule', reason='anomaly_rule')


def combined_message(result, facts_list, guide):
    sounds = ' · '.join(f['sound'] for f in facts_list)
    causes = [f['possible_causes'] for f in facts_list if f.get('coverage') == 'direct']
    actions = [f['actions'] for f in facts_list]
    cause = (' / '.join(causes) + ' 가능성이 있어요.') if causes else '소리만으로 원인을 판단하기 어려워요.'
    return dict(
        title=f'{sounds} + 평소와 다른 소리',
        message=(f'원인 후보: {cause}\n'
                 f'같은 시간 세탁기 소리 전체도 평소 정상 범위를 벗어났어요 (정상 허용선의 {result["ratio"]:.2f}배).\n\n지금 할 일\n'
                 '① 일시정지 후 통이 완전히 멈출 때까지 기다려 주세요.\n'
                 f'② {" ".join(actions)}\n'
                 '③ 조치 후에도 같은 알림이 이어지면 서비스센터 점검을 받아 주세요.'),
        source='rule', reason='combined_rule', reference_url=guide.get('source_url'),
        reference_coverage='direct' if causes else 'general_only')


def repeat_message(summary):
    beep = ' 원인을 모르는 "삐" 소리도 반복됐어요.' if '861Hz' in summary['level'] else ''
    return dict(
        title='세탁기 점검 권장 (반복)',
        message=('최근 세탁 3번 중 2번 이상, 세탁기 소리가 평소 정상 범위를 벗어난 구간이 이어졌어요.' + beep + '\n\n지금 할 일\n'
                 '① 서비스센터 점검을 권장해요.\n'
                 '② 상담할 때 이 기록(세탁 기록 화면)을 함께 보여 주세요.'),
        source='rule', reason='repeat_rule')


def wash_summary_message(summary):
    """One completed-wash message; held windows are not declared clean or separated."""
    counts = summary.get('stage_counts', {})
    return dict(title='세탁 종료 · 평소와 다른 소리 확인',
        message=(f"이번 세탁에서 평소 정상 범위를 벗어난 소리가 연속으로 감지됐어요. "
                 f"분석 {summary.get('windows', 0)}구간 중 이상 카운트 {counts.get('이상 카운트', 0)}구간, "
                 f"생활 소음으로 판단해 보류한 구간은 {counts.get('생활 소음 보류', 0)}개예요.\n\n"
                 '다음 세탁에서도 같은 소리가 이어지는지 확인하고, 반복되면 서비스센터에 기록을 보여 주세요.'),
        source='rule', reason='wash_summary_rule')
