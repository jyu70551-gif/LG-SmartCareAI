"""Readable before/after evidence, including remaining errors and held cases."""
import argparse,json,html
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',required=True);args=ap.parse_args();root=Path(args.data_root)
    gallery=root/'outputs/normal_cycle_waveforms_20261208';out=gallery/'representative_joint_demo_20261209'
    demo=json.loads((out/'results.json').read_text(encoding='utf8'));stress=json.loads((out/'cofire_comparison.json').read_text(encoding='utf8'))
    training=json.loads((root/'outputs/larco_eval/representative_joint_v1/results.json').read_text(encoding='utf8'))
    names={'normal':'정상·배경','hold':'보류','inlet_hiss':'급수','unbalance_knock':'치우침','rattle_buzz':'진동','coin_hits':'금속','snag_squeal':'마찰','bearing_wear':'베어링'}
    esc=html.escape
    labels=lambda xs:' · '.join(names[x] for x in xs) or '통과 없음'
    body='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>대표 소리 공동 분류 · 전후 비교</title><style>body{font:16px/1.7 system-ui;max-width:1200px;margin:auto;padding:25px;background:#f3f6fa;color:#192d43}section{background:white;padding:20px;margin:18px 0;border:1px solid #dde5ee;border-radius:12px}table{width:100%;border-collapse:collapse}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}audio{width:240px;max-width:100%}.warn{background:#fff1d5;padding:12px}</style><h1>10초 대표 소리 → 다섯 구간 중 3표</h1><section><p>정상·배경을 포함한 7종을 공동 학습하고, 각 10초 구간에서 대표 하나를 선택합니다. 점수 0.6 미만 또는 1·2위 차이 0.1 미만은 보류합니다. 정상과 보류는 이상 후보에 투표하지 않습니다.</p><p class="warn">동일 참고음이 학습과 합성 비교에 재사용되었습니다. 아래 결과는 개발 점검이며 새로운 기기에 대한 일반화 정확도가 아닙니다. 대표 하나로 요약하므로 같은 구간의 부차적인 소리를 놓칠 수 있습니다.</p><a href="http://127.0.0.1:8034/">실제 모델로 분석하기</a></section>'''
    body+='<section><h2>기존 시연 파일 8개 · 같은 50초 입력</h2><table><tr><th>음원</th><th>이전 통과 종류</th><th>새 10초별 대표</th><th>새 최종</th><th>듣기</th></tr>'
    for r in demo['rows']:
        reps=[x['label'] for x in r['result']['window_representatives']];passed=[x['label'] for x in r['result']['decisions'] if x['passed']]
        body+=f'<tr><td>{esc(r["title"])} · {r["variant"]}</td><td>{labels(r["old_passed"])}</td><td>{" / ".join(names[x] for x in reps)}</td><td>{labels(passed)}</td><td><audio controls preload="none" src="{esc(r["audio_url"])}"></audio></td></tr>'
    body+='</table></section><section><h2>기존 문제 사례 7개 · 같은 50초 미리듣기로 두 모델 재평가</h2><p>과거 180초 판정과 구간 정렬이 다릅니다. 아래 이전·새 결과는 모두 동일한 50초를 사용했습니다. 6번은 여전히 진동 참고음을 금속으로 통과시키며, 3·5·7번은 보류됩니다.</p><table><tr><th>번호</th><th>참고 종류</th><th>이전 통과</th><th>새 대표들</th><th>새 통과</th><th>듣기</th></tr>'
    for r in stress['rows']:
        body+=f'<tr><td>{r["number"]}</td><td>{names[r["expected_kind"]]}</td><td>{labels(r["before"])}</td><td>{" / ".join(names[x] for x in r["representatives"])}</td><td>{labels(r["after"])}</td><td><audio controls preload="none" src="{esc(r["audio_url"])}"></audio></td></tr>'
    test=training['evaluation']['test'];body+='</table></section>'
    body+=f'<section><h2>남은 한계</h2><p>10초 정상·배경 평가 입력 {test["normal_samples"]}개 중 {test["normal_misclassified_as_event"]}개는 이벤트 대표로 선택되었습니다. 이는 50초 단위 오탐률이 아닙니다. 외부 단계 추정은 이번 공동 분류에서 참고 표시로 사용하며 강제 차단 조건으로 사용하지 않습니다. 베어링은 인공 합성 학습 자료이며 실제 고장 원본 검증이 부족합니다.</p></section>'
    body+='<script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>'
    (out/'index.html').write_text(body,encoding='utf8')
    print('REPRESENTATIVE_COMPARISON_READY with eight demo inputs, seven difficult inputs and explicit residual errors')


if __name__=='__main__':main()
