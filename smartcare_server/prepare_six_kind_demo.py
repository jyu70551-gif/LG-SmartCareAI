"""Extend the existing eight examples with rattle and synthetic bearing, without retraining."""
import argparse,html,json,shutil,zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from audio_model_utils import pcm,sha,reference_wave,repeat_to_length,peak_limited_boost,SR
from representative_runtime import RepresentativeEvaluator


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',required=True);args=ap.parse_args();root=Path(args.data_root)
    gallery=root/'outputs/normal_cycle_waveforms_20261208';oldfolder=gallery/'demo_audio_50s_20261209';pack=gallery/'reference_model_pack_20261209'
    old=json.loads((oldfolder/'results.json').read_text(encoding='utf8'));sources=json.loads((pack/'manifest.json').read_text(encoding='utf8'))
    out=gallery/'demo_six_kinds_20261210';out.mkdir(exist_ok=True)
    for name in ['mixtures','backgrounds','references','source_originals']:(out/name).mkdir(exist_ok=True)
    torch.set_num_threads(2);evaluator=RepresentativeEvaluator();rows=[];references=[]
    def write(name,wave):
        if np.abs(wave).max()>1.00001:raise ValueError('Peak exceeds PCM range')
        sf.write(out/name,pcm(wave),SR,subtype='PCM_16')
    def evaluate(row):
        wave,sr=sf.read(out/row['demo_url'],dtype='int16');assert sr==SR and wave.shape==(800000,)
        result=evaluator.evaluate(wave,row['id']);row.update(result=result,input_sha256=sha(out/row['demo_url']),
                 passed_kinds=[d['label'] for d in result['decisions'] if d['passed']])
        row['expected_passed']=row['expected_label'] in row['passed_kinds'];rows.append(row)
        print('SIX_KIND',row['id'],[r['label'] for r in result['window_representatives']],row['passed_kinds'],flush=True)
    # Preserve all existing demo bytes and reevaluate them with the selected classifier.
    for r in old['rows']:
        for key in ['demo_url','background_url']:
            p=Path(r[key]);shutil.copy2(oldfolder/p,out/p)
        evaluate(dict(id=r['id'],title=r['title'],variant=r['variant'],expected_label=r['expected_label'],demo_url=r['demo_url'],
                      background_url=r['background_url'],common_mix_gain=r['common_mix_gain'],
                      provenance_note='기존 50초 시연 파일을 바이트 그대로 유지',synthetic_fault_source=False))
    for ref in old['references']:
        for key in ['original_url','boosted_url']:shutil.copy2(oldfolder/ref[key],out/ref[key])
        references.append(dict(id=ref['id'],title=ref['title'],original_url=ref['original_url'],boosted_url=ref['boosted_url']))
    bg60,sr=sf.read(pack/sources['backgrounds']['spin']['audio_url'],dtype='int16');assert sr==SR
    raw_background=bg60[5*SR:55*SR].astype(np.float64)/32768;assert len(raw_background)==800000
    definitions=[('rattle_lg','lg_9','덜덜 진동 · LG 참고음','rattle_buzz',False),
                 ('bearing_synthetic','bearing_1','베어링 마모 · 학습 합성 참고음','bearing_wear',True)]
    new_refs=[]
    for identity,source_id,title,label,synthetic in definitions:
        ref=next(r for r in sources['references'] if r['id']==source_id);path=pack/ref['original_url'];assert sha(path)==ref['source_sha256']
        original_name='source_originals/'+identity+path.suffix;shutil.copy2(path,out/original_name)
        wave=reference_wave(path);boost,ref_processing=peak_limited_boost(wave)
        original_url='references/'+identity+'_original.wav';boosted_url='references/'+identity+'_plus24_limited.wav'
        write(original_url,wave);write(boosted_url,boost)
        component,recipe=repeat_to_length(wave,50*SR);component24,processing=peak_limited_boost(component)
        versions={'original':component,'plus24':component24}
        common=min(1.,.95/max(float(abs(raw_background).max()),*(float(abs(raw_background+c).max()) for c in versions.values())))
        background_url='backgrounds/'+identity+'_50s.wav';write(background_url,raw_background*common)
        note=('실제 베어링 고장 녹음이 아닌 기존 인공 베어링 양성 학습 입력. 원래 배경음도 포함됨.' if synthetic
              else 'LG 진동 참고 파일 전체를 50초 반복. 실제 고장 원인이나 같은 기기라는 정답은 아님.')
        for variant,c in versions.items():
            name='mixtures/'+identity+'_'+variant+'_50s.wav';write(name,(raw_background+c)*common)
            evaluate(dict(id=identity+'_'+variant,title=title,variant=variant,expected_label=label,demo_url=name,
                          background_url=background_url,common_mix_gain=common,synthetic_fault_source=synthetic,
                          provenance_note=note,source_sha256=ref['source_sha256'],component_recipe=recipe,
                          boost_processing=processing if variant=='plus24' else None,
                          component_background_rms_db=float(20*np.log10(np.sqrt(np.mean(c*c))/np.sqrt(np.mean(raw_background**2))))))
        reference=dict(id=identity,title=title,source_id=source_id,source_filename=ref['source_filename'],source_sha256=ref['source_sha256'],
                       source_original_url=original_name,original_url=original_url,boosted_url=boosted_url,
                       synthetic_fault_source=synthetic,provenance_note=note,processing=ref_processing)
        references.append(reference);new_refs.append(reference)
    # One source comparison containing all six kinds, with original and boosted blocks.
    blocks=[];segments=[];cursor=0
    for variant,key in [('original','original_url'),('plus24','boosted_url')]:
        for ref in references:
            if blocks:blocks.append(np.zeros(SR));cursor+=1
            wave,sr=sf.read(out/ref[key],dtype='float64');assert sr==SR
            segments.append(dict(id=ref['id'],variant=variant,start_s=cursor,end_s=cursor+len(wave)/SR))
            blocks.append(wave);cursor+=len(wave)/SR
    write('six_kinds_original_plus24_compare.wav',np.concatenate(blocks))
    controls=[]
    for ref in new_refs:
        row=next(r for r in rows if r['id']==ref['id']+'_original');w,sr=sf.read(out/row['background_url'],dtype='int16')
        result=evaluator.evaluate(w,ref['id']+'_background');controls.append(dict(id=ref['id'],passed_kinds=[d['label'] for d in result['decisions'] if d['passed']]))
    evaluator.verify_unchanged()
    data=dict(model='representative_joint_v1',rows=rows,references=references,segments=segments,model_hashes=evaluator.hashes,
              example_count=12,event_kind_count=6,training_performed=False,weights_changed=False,
              background_source=dict(filename='180227_1821.mp3',original_start_s=4105,original_end_s=4155,
                                     note='Same background as existing demos; automatic spin label, not verified water-free audio.'),
              background_controls=controls,limitations=['Bearing demo is an existing synthetic training input, not a real bearing-fault recording.',
              'These reference sources were used in development/training; do not report results as unseen-source accuracy.',
              '+24dB is pre-gain before peak limiting, not a guaranteed net 24dB RMS change.',
              'Synthetic reference recordings retain their original machine/background sound.'])
    (out/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>6종 시연 음원</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:auto;padding:25px;background:#f3f6fa}section,article{padding:20px;background:white;margin:16px 0;border:1px solid #ddd;border-radius:12px}audio{width:100%}.note{background:#fff1d5;padding:12px}a{color:#155d95}</style><h1>6종 · 원본 음량과 +24dB · 50초 시연</h1><section><p>각 종류 2버전, 총 12개입니다. 파일 분석 화면에서 실제 모델을 다시 실행할 수 있습니다.</p><p class="note">베어링은 실제 고장 원음이 아닌 기존 인공 학습 입력입니다. +24dB는 피크 제한 전 증폭량입니다. 배경·반복·참고음 재사용이 있는 개발 시연이며 일반화 성능 평가가 아닙니다.</p><a href="http://127.0.0.1:8034/">실제 모델로 분석하기</a> · <a href="demo_six_kinds.zip" download>전체 ZIP</a><p>원음·증폭음을 6종 모두 이어 붙인 비교 파일</p><audio controls preload="none" src="six_kinds_original_plus24_compare.wav"></audio><a href="six_kinds_original_plus24_compare.wav" download>비교 WAV 다운로드</a></section>'''
    names={'normal':'정상·배경','hold':'보류','inlet_hiss':'급수','unbalance_knock':'치우침','rattle_buzz':'진동','coin_hits':'금속','snag_squeal':'마찰','bearing_wear':'베어링'}
    for row in rows:
        reps=[names[r['label']] for r in row['result']['window_representatives']]
        page+=f'<article><h2>{html.escape(row["title"])} · {"원본 음량" if row["variant"]=="original" else "+24dB 피크 제한"}</h2><p>{html.escape(row["provenance_note"])}</p><audio controls preload="none" src="{row["demo_url"]}"></audio><a href="{row["demo_url"]}" download>50초 WAV 다운로드</a><p>10초별 대표: {" / ".join(reps)}</p><p>최종: {" · ".join(names[x] for x in row["passed_kinds"]) or "보류"}</p></article>'
    page+='<script>document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO")document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()})},true)</script></html>'
    (out/'index.html').write_text(page,encoding='utf8')
    with zipfile.ZipFile(out/'demo_six_kinds.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!='demo_six_kinds.zip':z.write(p,p.relative_to(out))
    print('SIX_KIND_READY 12 demos, unchanged selected model, MB',round((out/'demo_six_kinds.zip').stat().st_size/1024**2,1))


if __name__=='__main__':main()
