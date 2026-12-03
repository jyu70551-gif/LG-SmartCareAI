'use strict';
const $ = id => document.getElementById(id);
const state = {rows: [], limit: 5, expanded: null, details: new Map(), busy: false, saving: false, tableKey: ''};
const names = {coin_hits: '금속 충돌음', unbalance_knock: '세탁물 쏠림음', rattle_buzz: '덜덜 떨림음',
  snag_squeal: '끽끽 마찰음', inlet_hiss: '급수 물소리', bearing_wear: '평소와 다른 회전음',
  door_lock: '도어 잠금음', door_unlock: '도어 해제음', gear_click: '기어 작동음'};
const node = (tag, cls, text) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
};
const number = n => Number(n || 0).toLocaleString('ko-KR', {maximumFractionDigits: 2});
function date(value) {
  const d = new Date(value);
  return Number.isNaN(d.valueOf()) ? '—' : new Intl.DateTimeFormat('ko-KR', {timeZone: 'Asia/Seoul',
    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false}).format(d);
}
async function api(path, options) {
  const response = await fetch(path, {cache: 'no-store', ...options});
  if (!response.ok) throw new Error(`요청을 처리하지 못했습니다. (${response.status})`);
  return response.json();
}
function error(message) { $('error').textContent = message; $('error').hidden = !message; }
function visible() { return state.rows.filter(r => $('includeTests').checked || !r.is_test); }
function pushStatus(row) {
  const p = row.push_counts || {};
  if (p.failed) return [`실패 ${p.failed}건${p.accepted_by_provider ? ` · 접수 ${p.accepted_by_provider}건` : ''}`, 'failed'];
  if (p.pending) return ['결과 대기', ''];
  if (p.accepted_by_provider) return [`접수 ${p.accepted_by_provider}건`, 'ok'];
  if (p.not_configured) return ['미설정', ''];
  return [row.notification_count ? '전송 기록 없음' : '—', ''];
}
function shortAdvice(row) {
  if (!row.latest_message) return row.notification_count ? '안내 생성 중 또는 실패' : '—';
  return row.latest_message.includes('②') ? row.latest_message.split('②').slice(1).join('②').trim()
    : row.latest_message.replace(/\s+/g, ' ').trim();
}
function render() {
  const all = visible(), rows = all.slice(0, state.limit);
  $('recordCount').textContent = `${all.length}건`;
  $('showMore').hidden = state.limit >= all.length;
  const key = JSON.stringify([rows, state.expanded]);
  if (key === state.tableKey) return;
  state.tableKey = key;
  const body = $('records'); body.replaceChildren();
  if (!rows.length) {
    const tr = node('tr'), td = node('td', 'empty', '표시할 기록이 없습니다.'); td.colSpan = 6;
    tr.append(td); body.append(tr); return;
  }
  for (const row of rows) {
    const tr = node('tr', `record-row${row.id === state.expanded ? ' open' : ''}`);
    const sound = node('td', 'sound', (row.latest_title || names[row.latest_label] || row.latest_label || '감지 기록 없음').replace(/ 감지$/, ''));
    if (row.is_test) sound.append(node('span', 'test-label', '검증용'));
    if (row.anomaly_level) sound.append(node('span', `anomaly-label ${levelClass(row.anomaly_level)}`, `정상 범위 판정: ${row.anomaly_level}`));
    const advice = node('td', 'advice'); advice.append(node('span', '', shortAdvice(row)));
    const [text, kind] = pushStatus(row);
    const toggle = node('button', 'row-toggle', state.expanded === row.id ? '접기' : '상세');
    toggle.type = 'button'; toggle.setAttribute('aria-expanded', String(state.expanded === row.id));
    toggle.setAttribute('aria-label', `${date(row.created_at)} 기록 ${state.expanded === row.id ? '접기' : '상세 보기'}`);
    toggle.addEventListener('click', () => toggleDetail(row.id));
    const buttonCell = node('td'); buttonCell.append(toggle);
    tr.append(node('td', 'date', date(row.created_at)), sound,
      node('td', 'occurrences', `${row.event_count || 0}개`), advice, node('td', `status ${kind}`, text), buttonCell);
    body.append(tr);
    if (state.expanded === row.id) {
      const detailRow = node('tr'), cell = node('td', 'expanded-cell'); cell.colSpan = 6; cell.id = `detail-${row.id}`;
      detailRow.append(cell); body.append(detailRow);
      if (state.details.has(row.id)) renderDetail(cell, state.details.get(row.id));
      else cell.append(node('p', 'event-summary', '상세 기록을 불러오는 중입니다.'));
    }
  }
}
async function toggleDetail(id) {
  if (state.saving) return;
  state.expanded = state.expanded === id ? null : id;
  render();
  const url = new URL(location.href);
  if (state.expanded) url.searchParams.set('session', id); else url.searchParams.delete('session');
  history.replaceState(null, '', url);
  if (!state.expanded) return;
  try {
    const data = await api(`/api/sessions/${encodeURIComponent(id)}`);
    state.details.set(id, data);
    const cell = document.getElementById(`detail-${id}`);
    if (state.expanded === id && cell) renderDetail(cell, data);
  } catch (e) { error(e.message); }
}
const kindNames = {event: '', anomaly: '정상 범위 이탈 · ', combined: '이벤트음 + 정상 범위 이탈 · ', repeat: '반복 · '};
function levelClass(level) {
  return level.startsWith('고장') ? 'warn' : level.startsWith('평소와 다름') || level.startsWith('센서') || level.startsWith('주의') ? 'notice' : '';
}
function anomalyRecord(data) {
  const s = data.session.anomaly_summary, counts = data.anomaly_stage_counts || {};
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const area = section(`정상 범위 판정 ${s ? s.level : (total ? '세탁 진행 중' : '기록 없음')}`);
  area.append(node('p', 'message-meta', '세탁기 소리 전체가 평소 정상 소리(becken 정상 세탁 30회)와 얼마나 다른지 10초마다 판정합니다. 생활 소음이 섞인 조각은 보류하고, 이상 조각이 2번 연속이면 경보, 최근 세탁 3번 중 2번 경보면 반복으로 봅니다.'));
  const table = node('table', 'event-table');
  const rows = [['판정 조각', `${total}개`], ...['이상 카운트', '생활 소음 보류', '크기만 변함', '무음'].map(k => [k, `${counts[k] || 0}개`])];
  if (s) rows.push(['경보', s.alarms.length ? s.alarms.map(a => `${number(a.start_sec)}초 (정상 허용선의 ${number(a.ratio)}배)`).join(', ') : '없음'],
    ['반복 판단 기록', s.recorded_in_history ? '세탁 기록에 포함' : `짧은 세션이라 제외 (${s.min_windows}조각 미만)`]);
  for (const [key, value] of rows) { const tr = node('tr'); tr.append(node('th', '', key), node('td', '', value)); table.append(tr); }
  area.append(table);
  const windows = [...(data.anomaly_windows || [])].sort((a, b) => a.start_s - b.start_s);
  if (windows.length) {
    const detail = node('table', 'event-table'), head = node('tr');
    for (const text of ['구간', '판정', '정상 허용선 대비', '생활 소음 확률']) head.append(node('th', '', text));
    detail.append(head);
    for (const w of windows) {
      const tr = node('tr');
      for (const text of [`${number(w.start_s)}–${number(w.start_s + 10)}초`, w.alarm_start ? `${w.stage} · 경보 시작` : w.stage,
        w.ratio == null ? '—' : `${number(w.ratio)}배`, w.noise_prob == null ? '—' : number(w.noise_prob)]) tr.append(node('td', '', text));
      detail.append(tr);
    }
    area.append(detail);
  }
  return area;
}
function section(title) {
  const el = node('details'); el.append(node('summary', '', title)); return el;
}
function renderDetail(cell, data) {
  cell.replaceChildren();
  const sid = data.session.id, top = node('div', 'detail-top');
  top.append(node('span', '', `분석 ${number(data.session.processed_seconds)}초 · 안내 ${data.notifications.length}건 · 기록 ${sid.slice(0, 8)}`));
  const raw = node('a', '', '원본 기록'); raw.href = `/api/sessions/${encodeURIComponent(sid)}`;
  raw.target = '_blank'; raw.rel = 'noopener'; top.append(raw); cell.append(top);
  cell.append(supportRecord(data), anomalyRecord(data), customerChecks(data));
  const eventSection = section(`감지 구간 ${data.events.length}개`), table = node('table', 'event-table');
  const head = node('thead'), headRow = node('tr');
  for (const text of ['구간', '소리', '모델 점수', '판단']) headRow.append(node('th', '', text));
  head.append(headRow); table.append(head);
  const windows = new Map(data.windows.map(w => [w.id, w]));
  const events = data.events.map(e => ({...e, start: e.audio_start_s ?? (windows.get(e.window_id)?.start_s ?? 0) + e.onset_s,
    end: e.audio_end_s ?? (windows.get(e.window_id)?.start_s ?? 0) + e.offset_s})).sort((a, b) => a.start - b.start);
  const tbody = node('tbody');
  for (const e of events) {
    const tr = node('tr');
    for (const text of [`${number(e.start)}–${number(e.end)}초`, names[e.label] || e.label, Number(e.score).toFixed(4),
      ({notify: '알림', cooldown: '중복 억제', normal: '정상음'})[e.alert_decision] || e.alert_decision]) tr.append(node('td', '', text));
    tbody.append(tr);
  }
  table.append(tbody); eventSection.append(table); cell.append(eventSection);
  const notices = section('안내 원문');
  if (!data.notifications.length) notices.append(node('p', 'message-meta', '안내 기록이 없습니다.'));
  for (const n of data.notifications) notices.append(node('p', 'message-title', (kindNames[n.kind] || '') + (n.title || '안내 생성 중 또는 실패')),
    node('p', 'message', n.message || '저장된 안내문이 없습니다.'),
    node('p', 'message-meta', `${n.source === 'llm' ? n.model : '기본 안내'} · ${date(n.created_at)}`));
  cell.append(notices);
  const normalNotes = data.consultation_notes.filter(n => !n.author.startsWith('System -'));
  const notes = section(`상담 메모 ${normalNotes.length}건`);
  for (const n of normalNotes) {
    const article = node('article', 'note');
    article.append(node('div', 'note-meta', `${n.author} · ${date(n.created_at)}`), node('p', '', n.content));
    if (n.confirmed_cause) article.append(node('p', 'confirmed', `확인된 원인: ${n.confirmed_cause}`));
    notes.append(article);
  }
  notes.append(noteForm(sid)); cell.append(notes);
  const system = data.consultation_notes.filter(n => n.author.startsWith('System -'));
  if (system.length) {
    const logs = section(`시스템 메모 ${system.length}건`);
    for (const n of system) logs.append(node('p', 'message system-note', `${date(n.created_at)} · ${n.content}`));
    cell.append(logs);
  }
}
const stageNames = {unknown: '미확인', soak: '불림', inlet: '급수', wash: '세탁', spin: '탈수', ended: '종료'};
const stageSources = {unknown: '미확인', model: '모델 추정', device: '기기 정보', customer: '고객 입력', test_metadata: '검증 자료'};
function supportRecord(data) {
  const area = section('상담용 소음 기록');
  const display = node('div'); area.append(display);
  const renderSummary = summary => {
    display.replaceChildren();
    const groups = summary?.facts?.groups || [];
    const windows = data.windows || [];
    const table = node('table', 'event-table');
    const entries = [
      ['발생 시각', data.events.some(e => e.occurred_at) ? date(data.events.find(e => e.occurred_at).occurred_at) : '미확인 (촬영·녹음 시각 정보 없음)'],
      ['감지 기록 시각', data.events[0]?.detected_at ? date(data.events[0].detected_at) : '—'],
      ['동작 단계', [...new Set(windows.map(w => `${stageNames[w.stage_estimate] || '미확인'}${w.stage_source && w.stage_source !== 'unknown' ? ` · ${stageSources[w.stage_source] || w.stage_source}` : ''}${w.stage_confidence != null ? ` · 점수 ${number(w.stage_confidence)}` : ''}`))].join(', ') || '미확인'],
      ['반복 횟수', groups.length ? groups.map(g => `${g.sound} ${g.repeat_count}회`).join(', ') + ' (한 세탁 내 발생 묶음)' : '미집계'],
      ['발생 조건', [...new Set(windows.flatMap(w => Object.entries(w.conditions || {}).map(([key, value]) =>
        `${({course: '코스', spin_rpm: '탈수 속도(rpm)', load_kg: '세탁물 무게(kg)', water_level: '수위'})[key] || key}: ${value}`)))].join(' / ') || '미확인']
    ];
    for (const [key, value] of entries) {
      const tr = node('tr'); tr.append(node('th', '', key), node('td', '', value)); table.append(tr);
    }
    display.append(table);
    if (summary) {
      display.append(node('p', 'message-meta', `${summary.source === 'llm' ? 'AI 상담 요약 · ' + summary.model : '기록 기반 요약'} · ${date(summary.created_at)}`),
        node('p', 'message', summary.summary_text));
    } else display.append(node('p', 'message-meta', '아직 상담 요약이 없습니다.'));
    const representatives = groups.flatMap(g => g.representative_clips || []);
    const clips = representatives.length ? [...new Map(representatives.map(c => [c.clip_id,
      {id: c.clip_id, audio_start_s: c.start_audio_s, audio_end_s: c.end_audio_s}])).values()] : (data.audio_clips || []);
    if (!clips.length) display.append(node('p', 'message-meta', '보관된 음원이 없습니다. 새 입력의 이상 구간부터 자동 보관합니다.'));
    for (const clip of clips) {
      const window = windows.find(w => w.id === clip.window_id);
      const start = clip.audio_start_s ?? (window?.start_s || 0) + clip.start_s;
      const end = clip.audio_end_s ?? (window?.start_s || 0) + clip.end_s;
      display.append(node('p', 'message-meta', `자동 선별 음원 · ${number(start)}–${number(end)}초`));
      const audio = node('audio', 'evidence-audio'); audio.controls = true; audio.preload = 'none';
      audio.src = `/api/audio-clips/${encodeURIComponent(clip.id)}`;
      audio.setAttribute('aria-label', `${number(start)}초부터의 소음 기록 듣기`); display.append(audio);
    }
  };
  renderSummary(data.support_summary);
  const actions = node('div', 'form-footer'), feedback = node('span', 'form-feedback');
  const generate = node('button', '', '상담 요약 생성'); generate.type = 'button';
  feedback.setAttribute('role', 'status'); actions.append(feedback, generate); area.append(actions);
  generate.addEventListener('click', async () => {
    if (state.saving) return;
    state.saving = true; generate.disabled = true; feedback.textContent = '요약 생성 중…';
    try {
      data.support_summary = await api(`/api/sessions/${encodeURIComponent(data.session.id)}/support-summary`, {method: 'POST'});
      renderSummary(data.support_summary); feedback.textContent = '상담 요약이 저장됐습니다.';
    } catch (e) { feedback.textContent = e.message; }
    finally { state.saving = false; generate.disabled = false; }
  });
  return area;
}
function customerChecks(data) {
  const checks = data.customer_checks || [];
  const area = section(`고객 확인 ${checks.length}건`), list = node('div');
  const resultNames = {unknown: '미확인', resolved: '소리 사라짐', persists: '소리 지속', not_checked: '아직 확인하지 않음'};
  const renderChecks = () => {
    list.replaceChildren();
    for (const check of checks) {
      const item = node('article', 'note'); item.append(node('div', 'note-meta', `${check.author} · ${date(check.created_at)}`),
        node('p', '', check.observation));
      if (check.action_taken) item.append(node('p', '', `조치: ${check.action_taken}`));
      item.append(node('p', 'confirmed', `결과: ${resultNames[check.result] || check.result}`)); list.append(item);
    }
  };
  renderChecks(); area.append(list);
  const form = node('form');
  const authorLabel = node('label', '', '확인자'), author = node('input'); author.required = true; author.maxLength = 100; authorLabel.append(author);
  const observationLabel = node('label', '', '고객이 확인한 내용'), observation = node('textarea'); observation.rows = 2; observation.required = true; observation.maxLength = 3000; observationLabel.append(observation);
  const actionLabel = node('label', '', '고객이 수행한 조치 (선택)'), action = node('input'); action.maxLength = 2000; actionLabel.append(action);
  const resultLabel = node('label', '', '조치 후 결과'), result = node('select');
  for (const [key, name] of Object.entries(resultNames)) { const option = node('option', '', name); option.value = key; result.append(option); }
  resultLabel.append(result);
  const footer = node('div', 'form-footer'), feedback = node('span', 'form-feedback'), save = node('button', 'save-note', '확인 내용 저장');
  save.type = 'submit'; feedback.setAttribute('role', 'status'); footer.append(feedback, save);
  form.append(authorLabel, observationLabel, actionLabel, resultLabel, footer); area.append(form);
  form.addEventListener('submit', async event => {
    event.preventDefault(); if (state.saving) return;
    if (!author.value.trim() || !observation.value.trim()) { feedback.textContent = '확인자와 내용을 입력해 주세요.'; return; }
    state.saving = true; save.disabled = true; feedback.textContent = '저장 중…';
    try {
      const check = await api(`/api/sessions/${encodeURIComponent(data.session.id)}/customer-checks`, {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({author: author.value.trim(), observation: observation.value.trim(), action_taken: action.value.trim() || null, result: result.value})});
      checks.unshift(check); data.customer_checks = checks; renderChecks();
      area.querySelector('summary').textContent = `고객 확인 ${checks.length}건`;
      observation.value = ''; action.value = ''; result.value = 'unknown';
      feedback.textContent = '고객 확인 내용이 저장됐습니다. 상담 요약은 다시 펼치면 최신 내용으로 확인할 수 있습니다.';
      state.details.set(data.session.id, data);
    } catch (e) { feedback.textContent = e.message; }
    finally { state.saving = false; save.disabled = false; }
  });
  return area;
}
function noteForm(sid) {
  const form = node('form'), grid = node('div', 'form-grid');
  const authorLabel = node('label', '', '작성자'), author = node('input');
  author.name = 'author'; author.required = true; author.maxLength = 100; authorLabel.append(author);
  const causeLabel = node('label', '', '확인된 원인 (선택)'), cause = node('input');
  cause.name = 'confirmed_cause'; cause.maxLength = 2000; cause.placeholder = '실제 점검으로 확인한 경우'; causeLabel.append(cause);
  grid.append(authorLabel, causeLabel); form.append(grid);
  const textLabel = node('label', '', '상담 내용'), content = node('textarea');
  content.name = 'content'; content.required = true; content.maxLength = 5000; content.rows = 2; textLabel.append(content);
  const footer = node('div', 'form-footer'), feedback = node('span', 'form-feedback'), save = node('button', 'save-note', '메모 저장');
  feedback.setAttribute('role', 'status'); save.type = 'submit'; footer.append(feedback, save); form.append(textLabel, footer);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (state.saving) return;
    if (!author.value.trim() || !content.value.trim()) { feedback.textContent = '작성자와 내용을 입력해 주세요.'; return; }
    state.saving = true; save.disabled = true; feedback.className = 'form-feedback'; feedback.textContent = '저장 중…';
    try {
      const note = await api(`/api/sessions/${encodeURIComponent(sid)}/notes`, {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify({author: author.value.trim(),
          content: content.value.trim(), confirmed_cause: cause.value.trim() || null})});
      const data = state.details.get(sid); data.consultation_notes.unshift(note);
      const article = node('article', 'note'); article.append(node('div', 'note-meta', `${note.author} · ${date(note.created_at)}`), node('p', '', note.content));
      if (note.confirmed_cause) article.append(node('p', 'confirmed', `확인된 원인: ${note.confirmed_cause}`));
      form.before(article); content.value = ''; cause.value = '';
      form.parentElement.querySelector('summary').textContent = `상담 메모 ${data.consultation_notes.filter(n => !n.author.startsWith('System -')).length}건`;
      feedback.textContent = '저장됐습니다.';
    } catch (e) { feedback.className = 'form-feedback failed'; feedback.textContent = e.message; }
    finally { state.saving = false; save.disabled = false; }
  });
  return form;
}
async function refresh() {
  if (state.busy || state.saving) return;
  state.busy = true; $('refresh').disabled = true;
  try { state.rows = await api('/api/sessions?limit=100'); render(); error(''); }
  catch (e) { error(`기록을 불러오지 못했습니다. ${e.message}`); }
  finally { state.busy = false; $('refresh').disabled = false; }
}
$('refresh').addEventListener('click', refresh);
$('includeTests').addEventListener('change', () => { state.expanded = null; state.limit = 5; render(); });
$('showMore').addEventListener('click', () => { state.limit += 10; render(); });
refresh();
setInterval(() => { if (!document.hidden && !document.activeElement?.closest('form')) refresh(); }, 10000);
