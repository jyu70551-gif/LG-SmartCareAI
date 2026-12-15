"""scan.py 결과로 청취용 index.html을 만든다. 브라우저로 index.html을 열면 된다(같은 폴더의 clips/ 사용)."""
import csv, json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / 'outputs/normal_full_scan'
KO = {'inlet_hiss': '급수 쏴~', 'unbalance_knock': '쏠림 쿵쿵', 'rattle_buzz': '덜덜덜', 'coin_hits': '동전 딸깍',
      'snag_squeal': '끽끽', 'bearing_wear': '베어링 웅~', 'door_lock': '문 잠김', 'door_unlock': '문 열림',
      'gear_click': '기어 클릭'}

summary = json.loads((HERE / 'summary.json').read_text(encoding='utf-8'))
dets = list(csv.DictReader(open(HERE / 'detections.csv', encoding='utf-8-sig')))
wins = list(csv.DictReader(open(HERE / 'windows.csv', encoding='utf-8-sig')))
for d in dets:
    for k in ('window', 'start_s'): d[k] = int(d[k])
    for k in ('onset', 'offset', 'score'): d[k] = float(d[k])
    d['clip_start_s'] = float(d['clip_start_s'] or 0)
    d['normal'] = d['normal'] == 'True'; d['would_notify'] = d['would_notify'] == 'True'
states = {}
for w in wins: states.setdefault(w['file'], []).append(w['state'][:2] if w['state'] else '')
data = dict(summary=summary, dets=[d for d in dets if not d['normal']], states=states, ko=KO)

html = r'''<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>정상 세탁음 전체 스캔 — 이벤트 검출 청취</title>
<style>
body{font-family:"Malgun Gothic",system-ui,sans-serif;margin:24px;max-width:1200px;color:#222;background:#fafafa}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}
.muted{color:#666;font-size:13px}.kpis{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}
.kpi{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 14px;min-width:120px}
.kpi b{display:block;font-size:22px}.kpi span{font-size:12px;color:#666}
table{border-collapse:collapse;background:#fff;font-size:13px}td,th{border:1px solid #e3e3e3;padding:4px 8px;text-align:left}
.tl{display:flex;height:16px;border:1px solid #ccc;background:#fff;cursor:pointer;margin:2px 0}
.tl div{flex:1;min-width:0}.row{display:grid;grid-template-columns:230px 1fr 60px;gap:8px;align-items:center;font-size:12px}
.legend span{display:inline-block;margin-right:12px;font-size:12px}.legend i{display:inline-block;width:12px;height:12px;vertical-align:middle;margin-right:3px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 12px;margin:8px 0}
.card.sel{outline:3px solid #e8590c}.tag{display:inline-block;padding:1px 7px;border-radius:10px;background:#fde2cf;font-size:12px;margin-right:6px}
.tag.n{background:#d3f9d8}button{cursor:pointer;font-size:12px;margin-left:6px}
select{font-size:13px;padding:2px}audio{width:100%;margin-top:6px}
.bar{position:relative;height:10px;background:#eee;border-radius:3px;margin-top:4px}.bar i{position:absolute;top:0;bottom:0;background:#e8590c}
.bar .w{background:rgba(0,0,0,.12)}
</style></head><body>
<h1>정상 세탁음 전체 스캔 — 이벤트음 검출 결과</h1>
<div class="muted">정상 세탁 녹음을 처음부터 끝까지 서버와 같은 방식(10초 창, 현재 서비스 CRNN, postproc 임계값)으로 돌린 결과입니다. 정상 녹음이므로 여기 나온 이상 유형 검출은 모두 <b>오검출 후보</b>입니다(사람이 들어서 확인 필요).</div>
<div class="kpis" id="kpis"></div>
<h2>유형별</h2><div id="bylabel"></div>
<h2>녹음별 타임라인 <span class="muted">(색 = 라벨링된 동작 단계, 검은 선 = 이상 유형 검출 창 · 클릭하면 아래 목록이 그 녹음으로 필터링)</span></h2>
<div class="legend" id="legend"></div><div id="tls"></div>
<h2>검출 목록 — 들어보기</h2>
<div class="muted">각 오디오는 검출된 10초 창 + 앞뒤 10초(총 최대 30초, 16kHz 모노 = 모델이 듣는 소리)입니다. 주황 막대가 검출 구간, 회색이 모델 입력 10초 창입니다. ▶ 버튼은 검출 1초 전부터 재생합니다.</div>
<p>유형 <select id="fl"></select> 녹음 <select id="ff"></select> <label><input type="checkbox" id="fn"> 실제 알림이 나갔을 것만(세탁당 유형별 첫 검출)</label> <span id="cnt" class="muted"></span></p>
<div id="list"></div>
<script>
const D=__DATA__;const S=D.summary,KO=D.ko;const ko=l=>KO[l]?KO[l]+' ('+l+')':l;
const COL={'급수':'#74c0fc','세탁':'#69db7c','불림':'#ffe066','탈수':'#da77f2','전환':'#ced4da','종료':'#495057','':'#fff'};
const k=(b,s)=>`<div class="kpi"><b>${b}</b><span>${s}</span></div>`;
document.getElementById('kpis').innerHTML=k(S.recordings,'녹음 수')+k(S.hours+'시간',S.windows.toLocaleString()+'개 10초 창')+
 k(S.abnormal_windows,'이상 유형 검출 창 ('+(100*S.abnormal_windows/S.windows).toFixed(2)+'%)')+k(S.abnormal_events,'이상 유형 검출 건수')+
 k(S.recordings_with_alert+' / '+S.recordings,'알림이 1번 이상 나갔을 녹음')+k(S.alerts_total,'세탁당 첫 알림 합계');
const labs=Object.keys(S.abnormal_by_label).sort((a,b)=>S.abnormal_by_label[b]-S.abnormal_by_label[a]);
document.getElementById('bylabel').innerHTML='<table><tr><th>유형</th><th>검출 건수</th><th>알림 나갔을 녹음 수</th></tr>'+
 labs.map(l=>`<tr><td>${ko(l)}</td><td>${S.abnormal_by_label[l]}</td><td>${S.alerts_by_label[l]||0}</td></tr>`).join('')+'</table>'+
 '<p class="muted">단계별 이상 검출: '+Object.entries(S.abnormal_by_state).map(([s,c])=>s+' '+c).join(' · ')+
 ' &nbsp;|&nbsp; 정상 동작음(알림 안 함): '+Object.entries(S.normal_events_by_label).map(([l,c])=>ko(l)+' '+c).join(' · ')+'</p>';
document.getElementById('legend').innerHTML=Object.entries(COL).filter(([s])=>s).map(([s,c])=>`<span><i style="background:${c}"></i>${s}</span>`).join('');
const byF={};D.dets.forEach(d=>(byF[d.file]=byF[d.file]||new Set()).add(d.window));
document.getElementById('tls').innerHTML=S.per_file.map(p=>{const st=D.states[p.file]||[],hit=byF[p.file]||new Set();
 return `<div class="row"><span title="${p.file}">${p.file.slice(0,32)}</span><div class="tl" onclick="pick('${p.file.replace(/'/g,"\\'")}')">`+
 st.map((s,i)=>`<div style="background:${hit.has(i)?'#000':COL[s]??'#fff'}"></div>`).join('')+`</div><span>${p.abnormal_windows}창</span></div>`}).join('');
const fl=document.getElementById('fl'),ff=document.getElementById('ff'),fn=document.getElementById('fn');
fl.innerHTML='<option value="">전체</option>'+labs.map(l=>`<option value="${l}">${ko(l)}</option>`).join('');
ff.innerHTML='<option value="">전체</option>'+S.per_file.filter(p=>p.abnormal_events).map(p=>`<option>${p.file}</option>`).join('');
function pick(f){ff.value=byF[f]?f:'';render();document.getElementById('list').scrollIntoView()}
function mmss(s){s=Math.round(s);return Math.floor(s/60)+'분 '+String(s%60).padStart(2,'0')+'초'}
function render(){const L=D.dets.filter(d=>(!fl.value||d.label==fl.value)&&(!ff.value||d.file==ff.value)&&(!fn.checked||d.would_notify));
 document.getElementById('cnt').textContent=L.length+'건'+(L.length>300?' (앞 300건만 표시)':'');
 document.getElementById('list').innerHTML=L.slice(0,300).map((d,i)=>{const len=Math.min(30,d.start_s+20-d.clip_start_s),
  a=d.start_s+d.onset-d.clip_start_s,b=d.start_s+d.offset-d.clip_start_s,w0=d.start_s-d.clip_start_s;
  return `<div class="card"><span class="tag">${ko(d.label)}</span>${d.would_notify?'<span class="tag n">알림 발송 대상</span>':''}
  <b>${d.file}</b> · ${mmss(d.start_s+d.onset)} 지점 · 단계: ${d.state||'-'} · 확률 ${d.score.toFixed(3)} · 길이 ${(d.offset-d.onset).toFixed(2)}초
  <button onclick="play(${i},${Math.max(0,a-1)})">▶ 검출 1초 전부터</button>
  <div class="bar"><i class="w" style="left:${100*w0/len}%;width:${100*10/len}%"></i><i style="left:${100*a/len}%;width:${Math.max(.6,100*(b-a)/len)}%"></i></div>
  <audio id="a${i}" controls preload="none" src="${d.clip}"></audio></div>`}).join('')}
function play(i,t){const a=document.getElementById('a'+i);document.querySelectorAll('audio').forEach(x=>x!==a&&x.pause());
 a.preload='auto';const go=()=>{a.currentTime=t;a.play()};a.readyState>0?go():(a.addEventListener('loadedmetadata',go,{once:true}),a.load())}
[fl,ff,fn].forEach(e=>e.onchange=render);render();
</script></body></html>'''
(HERE / 'index.html').write_text(html.replace('__DATA__', json.dumps(data, ensure_ascii=False)), encoding='utf-8')
print('wrote', HERE / 'index.html')
