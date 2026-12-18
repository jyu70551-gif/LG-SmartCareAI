import { Component, lazy, Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { Activity, ChevronDown, Droplets, Lock, MessageCircle, Mouse, Play, RotateCcw, RotateCw, Search, Square, WashingMachine, Waves, X } from 'lucide-react'
import { conditions, courses, displayErrorCode, formatTime, useSimulator, type Condition, type Course, type Washer } from '../state/simulator'
import { connectBoard, disconnectBoard, isWebSerialSupported, sendToBoard, type BoardStatus } from '../board/serial'
import { playAnomaly, setAudioOutput, startNormal, stopAllAudio, stopAnomaly, stopNormal, supportsOutputSelection, type AnomalyType } from '../audio/mixer'
import { CONSULT_URL, diagnose, soundChatPath, type Diagnosis } from '../services/smartcare'
import { usePublishDisplayCode } from '../services/display'

const WasherScene = lazy(() => import('../models/WasherScene'))
const courseIcons = { wash: Waves, rinse: Droplets, spin: RotateCw }
const models = {
  front: { name: '트롬 드럼', axis: '전면 투입 · 수평 회전축' },
  top: { name: '통돌이', axis: '상단 투입 · 수직 회전축' },
}
const phases = { idle: '대기 중', running: '작동 중', paused: '정지됨', done: '완료' }
const outputStorageKey = 'smartcare.audioOutput'

function readStoredOutput() {
  try { return localStorage.getItem(outputStorageKey) ?? '' } catch { return '' }
}
function storeOutput(id: string) {
  try { if (id) localStorage.setItem(outputStorageKey, id); else localStorage.removeItem(outputStorageKey) }
  catch (error) { console.warn('Could not save audio output preference.', error) }
}

function AudioSettings({ delay, onDelayChange }: { delay: number; onDelayChange: (value: number) => void }) {
  const [supported] = useState(supportsOutputSelection)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [selected, setSelected] = useState('')
  const [message, setMessage] = useState('')
  const changing = useRef(false)

  const refresh = useCallback(async () => {
    try {
      const list = await navigator.mediaDevices.enumerateDevices()
      setDevices(list.filter(device => device.kind === 'audiooutput' && device.deviceId && device.deviceId !== 'default'))
    } catch (error) { console.warn('Could not list audio outputs.', error); setMessage('출력 장치 목록을 불러오지 못했습니다. Windows 기본 출력 장치를 확인해 주세요.') }
  }, [])

  useEffect(() => {
    if (!supported) return
    let live = true
    const restore = async () => {
      await refresh()
      const stored = readStoredOutput()
      if (!stored) return
      try { await setAudioOutput(stored); if (live) setSelected(stored) }
      catch (error) {
        console.warn('Saved audio output is unavailable; using the default.', error)
        try { await setAudioOutput('') } catch (fallbackError) { console.warn('Could not restore default audio output.', fallbackError) }
        storeOutput('')
        if (live) { setSelected(''); setMessage('저장된 장치를 사용할 수 없어 기본 출력 장치를 사용합니다.') }
      }
    }
    void restore()
    navigator.mediaDevices.addEventListener('devicechange', refresh)
    return () => { live = false; navigator.mediaDevices.removeEventListener('devicechange', refresh) }
  }, [refresh, supported])

  const changeOutput = async (id: string) => {
    if (changing.current) return
    changing.current = true
    try { await setAudioOutput(id); setSelected(id); storeOutput(id); setMessage('') }
    catch (error) {
      console.warn('Could not change audio output; using the default.', error)
      try { await setAudioOutput('') } catch (fallbackError) { console.warn('Could not restore default audio output.', fallbackError) }
      setSelected(''); storeOutput(''); setMessage('장치를 사용할 수 없어 기본 출력 장치를 사용합니다.')
    } finally { changing.current = false }
  }
  return <section className="card audio-settings" aria-labelledby="audio-heading">
    <h2 id="audio-heading">시연 음향 설정</h2>
    {supported ? <>
      <label htmlFor="audio-output">소리 출력 장치</label>
      <select id="audio-output" value={selected} onFocus={() => void refresh()} onChange={event => void changeOutput(event.target.value)}>
        <option value="">Windows 기본 출력 장치</option>
        {selected && !devices.some(device => device.deviceId === selected) && <option value={selected}>선택한 출력 장치</option>}
        {devices.map((device, index) => <option key={device.deviceId} value={device.deviceId}>{device.label || `출력 장치 ${index + 1}`}</option>)}
      </select>
      <p>장치가 보이지 않으면 Windows 기본 출력 장치를 블루투스 스피커로 설정해 주세요.</p>
    </> : <p>Windows 기본 출력 장치를 블루투스 스피커로 바꿔 주세요.</p>}
    {message && <p role="status">{message}</p>}
    <label htmlFor="audio-delay">화면 표시 지연: {delay}ms</label>
    <input id="audio-delay" type="range" min="0" max="3000" step="10" value={delay} onChange={event => onDelayChange(Number(event.target.value))} />
    <p>소리를 먼저 재생하고 설정한 시간 뒤에 이상 화면을 표시합니다.</p>
  </section>
}

class SceneBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() {
    return this.state.failed
      ? <div className="canvas-note" role="status">3D 모델을 표시할 수 없습니다. 브라우저의 WebGL 설정을 확인해 주세요.</div>
      : this.props.children
  }
}

function WasherIcon({ type }: { type: Washer }) {
  return <svg width="32" height="32" viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
    {type === 'front'
      ? <><rect x="6" y="3.5" width="20" height="25" rx="3" /><path d="M6 10h20M10 7h3m8 0h1" /><circle cx="16" cy="19" r="6" /><path d="M11 19c4-3 6 3 10 0" /></>
      : <><path d="M6 10h20l-2 16a3 3 0 0 1-3 2H11a3 3 0 0 1-3-2L6 10Zm0 0 2-5h16l2 5M7 14h18" /><path d="M12 8h8m-8 11h8" /></>}
  </svg>
}

const buttonNames: Record<AnomalyType, string> = { coin: '금속 충돌', impact: '탈수 치우침', rattle: '덜덜 진동', squeak: '끽끽 마찰', water: '급수 쉬익' }
const anomalyConditions: Record<AnomalyType, Condition> = {
  coin: 'S01',
  impact: 'UE',
  rattle: 'S03',
  squeak: 'S04',
  water: 'IE',
}
const buttonSignals: Record<string, AnomalyType> = { 'ANOMALY:COIN': 'coin', 'ANOMALY:IMPACT': 'impact', 'ANOMALY:RATTLE': 'rattle', 'ANOMALY:SQUEAK': 'squeak', 'ANOMALY:WATER': 'water' }
type Tab = 'sim' | 'chat'
type DiagState = { status: 'loading'; sound: AnomalyType } | { status: 'done'; sound: AnomalyType; result: Diagnosis }
  | { status: 'error'; sound: AnomalyType; message: string }

const WEEKDAYS = '일월화수목금토'

function useNow() {
  const [now, setNow] = useState(() => new Date())
  useEffect(() => {
    const timer = window.setInterval(() => setNow(new Date()), 15000)
    return () => window.clearInterval(timer)
  }, [])
  return now
}

function clock(now: Date) {
  return `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`
}

// iOS 상태바 아이콘 (셀룰러 막대 4개, 와이파이, 배터리). 색은 글자색(currentColor)을 따른다.
function StatusIcons() {
  return <span className="sbar-ic" aria-hidden="true">
    <svg width="17" height="11" viewBox="0 0 17 11" fill="currentColor">
      <rect x="0" y="7" width="3" height="4" rx="1" /><rect x="4.67" y="5" width="3" height="6" rx="1" />
      <rect x="9.33" y="2.5" width="3" height="8.5" rx="1" /><rect x="14" y="0" width="3" height="11" rx="1" />
    </svg>
    <svg width="15" height="11" viewBox="0 0 15 11" fill="currentColor">
      <path d="M7.5 2.3c2.1 0 4 .8 5.5 2.2l1.1-1.1A9.3 9.3 0 0 0 7.5.7 9.3 9.3 0 0 0 .9 3.4L2 4.5a7.8 7.8 0 0 1 5.5-2.2Z" />
      <path d="M7.5 5.4c1.3 0 2.4.5 3.3 1.3l1.1-1.1A6.2 6.2 0 0 0 7.5 3.8c-1.7 0-3.3.7-4.4 1.8l1.1 1.1c.9-.8 2-1.3 3.3-1.3Z" />
      <path d="M7.5 8.4c.5 0 1 .2 1.3.5L7.5 10.3 6.2 8.9c.3-.3.8-.5 1.3-.5Z" />
    </svg>
    <svg width="27" height="12" viewBox="0 0 27 12" fill="none">
      <rect x=".5" y=".5" width="23" height="11" rx="3.3" stroke="currentColor" opacity=".35" />
      <rect x="2" y="2" width="20" height="8" rx="2" fill="currentColor" />
      <path d="M25 4v4c.8-.3 1.4-1.1 1.4-2S25.8 4.3 25 4Z" fill="currentColor" opacity=".4" />
    </svg>
  </span>
}

// 아이폰 틀 (다이내믹 아일랜드·상태바·홈 바). lock 이면 잠금화면 배경.
function Iphone({ lock, children }: { lock?: boolean; children: ReactNode }) {
  const now = useNow()
  return <div className={'iphone' + (lock ? ' lock' : '')}>
    <div className="island" />
    <div className="sbar"><span>{clock(now)}</span><StatusIcons /></div>
    {children}
    <div className="home" />
  </div>
}

export function SoundChatPreview({ scenario }: { scenario: string }) {
  return <main className="sound-chat-preview">
    <Iphone>
      <iframe className="phone-chat" title="SmartCare 소리 알림 상담" allow="autoplay; fullscreen"
        src={`/sound/chat_uc2_${encodeURIComponent(scenario)}.html?embed`} />
    </Iphone>
  </main>
}

// 시뮬레이터 오른쪽의 고객 아이폰. 이상음이 나면 잠금화면에 LG ThinQ 알림이 오고, 누르면 같은 폰 안에서
// 소리 알림 챗봇(as_agent/sound_chat.py 8770의 아이폰 목업 챗봇)이 열린다. 방문 예약은 상담 앱의 같은 상담 기록으로 접수된다.
const phoneOpeningScreens = ['launch', 'splash', 'dashboard', 'connecting'] as const

function SoundChatOpening({ url }: { url: string }) {
  const [step, setStep] = useState(0)
  const screen = phoneOpeningScreens[step]
  useEffect(() => {
    if (!screen) return
    const timer = window.setTimeout(() => setStep(step + 1), 1000)
    return () => window.clearTimeout(timer)
  }, [screen, step])

  if (!screen) return <iframe className="phone-chat" title="SmartCare 소리 알림 상담" src={url} allow="autoplay; fullscreen" />
  return <section key={screen} className={`phone-opening phone-opening-${screen}`} aria-live="polite">
    {screen === 'launch' && <>
      <div className="phone-app-search"><Search size={18} /> 앱 검색</div>
      <div className="phone-app-result"><span className="sc-icon"><WashingMachine size={20} /></span><strong>SmartCare</strong></div>
    </>}
    {screen === 'splash' && <><WashingMachine size={48} aria-hidden="true" /><h2>SmartCare</h2></>}
    {screen === 'dashboard' && <>
      <h2>SmartCare 홈</h2>
      <div className="phone-opening-card"><WashingMachine size={28} aria-hidden="true" /><div><strong>세탁기</strong><p>새 소리 진단 결과가 도착했어요.</p></div></div>
      <div className="phone-opening-chat"><MessageCircle size={19} aria-hidden="true" /> AI 상담</div>
    </>}
    {screen === 'connecting' && <><span className="phone-opening-spinner" aria-hidden="true" /><p>소리 알림 상담을 여는 중</p></>}
  </section>
}

function PhonePanel({ diag, notify, chatUrl, onOpen, onHome, onClear }: {
  diag: DiagState | null; notify: boolean; chatUrl: string | null
  onOpen: (url: string) => void; onHome: () => void; onClear: () => void
}) {
  const now = useNow()
  const r = diag?.status === 'done' ? diag.result : undefined
  const top = r?.detected[0]
  const link = r?.chat_url
  const open = () => { if (link) onOpen(link) }
  const time = clock(now)
  return <aside className="phone-col" aria-label="고객 휴대폰">
    <Iphone lock={!chatUrl}>
      {chatUrl
        ? <SoundChatOpening key={chatUrl} url={chatUrl} />
        : <>
          <Lock className="lock-symbol" size={18} aria-hidden="true" />
          <div className="lock-date">{now.getMonth() + 1}월 {now.getDate()}일 ({WEEKDAYS[now.getDay()]})</div>
          <div className="lock-clock">{time}</div>
          {diag && notify
            ? <div className="noti-wrap" role="alert" aria-live="assertive">
              <div className="sc-noti-heading"><span>알림 센터</span><button type="button" className="sc-close" onClick={onClear} aria-label="알림 지우기"><X size={15} /></button></div>
              <div className={'sc-banner' + (link ? ' link' : '')} onClick={open} role={link ? 'button' : undefined} tabIndex={link ? 0 : undefined}
                onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open() } }}>
                <div className="sc-icon" aria-hidden="true"><WashingMachine size={22} /></div>
                <div className="sc-body">
                  <div className="sc-app"><span>SmartCare</span><span>지금</span></div>
                  {diag.status === 'loading' && <><b>세탁기 소리를 확인하고 있어요</b><p>방금 들린 소리를 AI가 분석하는 중이에요…</p></>}
                  {diag.status === 'error' && <><b>소리 진단을 하지 못했어요</b><p>{diag.message}</p></>}
                  {r && <>
                    <b>{r.title}</b>
                    <p>어플에서 상세 내역을 확인하세요!</p>
                  </>}
                </div>
              </div>
            </div>
            : <p className="lock-empty">세탁기 이상음 알림을 기다리는 중</p>}
        </>}
    </Iphone>
    {chatUrl && <button type="button" className="phone-back" onClick={onHome}>잠금화면으로</button>}
    {r && <div className="sc-meta">
      {top ? <>AI 판정: <strong>{top.name}</strong> {top.count}개 구간 · 모델 점수 {top.score.toFixed(2)}</> : 'AI 판정: 이상음 없음'}
      <br /><span>{r.model}{r.level_text ? ` · ${r.level_text}` : ''}</span>
    </div>}
  </aside>
}

function AnomalyWarning({ label, onDismiss }: { label: string; onDismiss: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const element = dialog.current
    element?.showModal()
    return () => element?.close()
  }, [])

  return <dialog ref={dialog} className="anomaly-warning" role="alertdialog"
    aria-labelledby="anomaly-warning-title" aria-describedby="anomaly-warning-detail"
    onCancel={event => { event.preventDefault(); onDismiss() }}>
    <span className="anomaly-warning-icon" aria-hidden="true">⚠️</span>
    <h2 id="anomaly-warning-title">경고! 이상음이 발생했습니다!</h2>
    <p id="anomaly-warning-detail">감지 유형: {label}</p>
    <button type="button" className="board-button" onClick={onDismiss}>확인</button>
  </dialog>
}

export function App() {
  const { state, dispatch } = useSimulator()
  const [view, setView] = useState(0)
  const [boardStatus, setBoardStatus] = useState<BoardStatus | 'unsupported'>('unsupported')
  const [boardConnecting, setBoardConnecting] = useState(false)
  const [boardError, setBoardError] = useState('')
  const [lastSignal, setLastSignal] = useState('없음')
  const [anomalyLabel, setAnomalyLabel] = useState('')
  const [showWarning, setShowWarning] = useState(false)
  const [audioDelayMs, setAudioDelayMs] = useState(800)
  const [diag, setDiag] = useState<DiagState | null>(null)
  const [tab, setTab] = useState<Tab>('sim')
  const [phoneChat, setPhoneChat] = useState<string | null>(null)
  const diagAbort = useRef<AbortController | null>(null)
  const runDiagnosis = useCallback((sound: AnomalyType) => {
    diagAbort.current?.abort()
    const controller = new AbortController()
    diagAbort.current = controller
    setDiag({ status: 'loading', sound })
    diagnose(sound, controller.signal)
      .then(result => { if (!controller.signal.aborted) setDiag({ status: 'done', sound, result }) })
      .catch(error => { if (!controller.signal.aborted) setDiag({ status: 'error', sound, message: (error as Error).message }) })
  }, [])
  const delayRef = useRef(audioDelayMs)
  delayRef.current = audioDelayMs
  const displayTimer = useRef<number | undefined>(undefined)
  const courseRef = useRef(state.course)
  courseRef.current = state.course
  const audioPaused = useRef(false)
  const active = state.phase === 'running'
  const activeRef = useRef(active)
  activeRef.current = active
  const model = models[state.washer]
  const seconds = Math.ceil(state.remainingMs / 1000)
  const remainingPercent = state.remainingMs / (courses[state.course].seconds * 10)
  const abnormal = state.condition !== 'normal'
  usePublishDisplayCode(displayErrorCode(state.condition))

  useEffect(() => {
    if (state.phase === 'done') stopNormal()
  }, [state.phase])

  useEffect(() => {
    if (isWebSerialSupported()) setBoardStatus('disconnected')
    return () => { window.clearTimeout(displayTimer.current); void disconnectBoard() }
  }, [])

  const startOperation = useCallback(() => {
    audioPaused.current = false
    dispatch({ type: 'start', now: performance.now() })
    void startNormal(courseRef.current)
  }, [dispatch])

  const handleSignal = useCallback((rawLine: string) => {
    const line = rawLine.trim().toUpperCase()
    setLastSignal(line || '(빈 줄)')
    const type = buttonSignals[line]
    if (type) {
      if (!audioPaused.current) {
        stopNormal()
        void playAnomaly(type, () => { if (activeRef.current && !audioPaused.current) void startNormal(courseRef.current) })
      }
      diagAbort.current?.abort()
      setDiag(null)
      runDiagnosis(type)
      window.clearTimeout(displayTimer.current)
      const show = () => {
        setAnomalyLabel(buttonNames[type])
        setShowWarning(true)
        setPhoneChat(null)
        dispatch({ type: 'condition', value: anomalyConditions[type] })
      }
      if (delayRef.current === 0) show()
      else displayTimer.current = window.setTimeout(show, delayRef.current)
      void sendToBoard('LED:RED')
    } else if (line === 'RESET') {
      window.clearTimeout(displayTimer.current)
      stopAnomaly()
      if (activeRef.current) {
        audioPaused.current = true
        dispatch({ type: 'stop', now: performance.now() })
        stopAllAudio()
      } else {
        startOperation()
      }
      setShowWarning(false)
      setAnomalyLabel('')
      diagAbort.current?.abort()
      setDiag(null)
      setPhoneChat(null)
      dispatch({ type: 'condition', value: 'normal' })
      void sendToBoard('LED:OFF')
    } else {
      console.debug('Ignored board line:', rawLine)
    }
  }, [dispatch, startOperation, runDiagnosis])

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return
      if (event.key === '1') handleSignal('ANOMALY:COIN')
      else if (event.key === '2') handleSignal('ANOMALY:IMPACT')
      else if (event.key === '3') handleSignal('ANOMALY:RATTLE')
      else if (event.key === '4') handleSignal('ANOMALY:SQUEAK')
      else if (event.key === '5') handleSignal('ANOMALY:WATER')
      else if (event.key === '0') handleSignal('RESET')
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [handleSignal])

  const toggleOperation = () => {
    if (!active) {
      startOperation()
      return
    }
    audioPaused.current = true
    dispatch({ type: 'stop', now: performance.now() })
    stopAllAudio()
  }

  const connectAndStartDemo = async () => {
    setBoardConnecting(true)
    setBoardError('')
    try {
      if (!await connectBoard(handleSignal, setBoardStatus)) return
      startOperation()
    } catch (error) {
      console.warn('Could not connect to the board.', error)
      setBoardError('보드에 연결하지 못했습니다. USB 연결을 확인하고 시리얼 모니터를 닫은 뒤 다시 시도해 주세요.')
    } finally {
      setBoardConnecting(false)
    }
  }
  const boardLabel = boardStatus === 'connected' ? '연결됨' : boardStatus === 'lost' ? '연결 끊김' : boardStatus === 'unsupported' ? 'Chrome 또는 Edge에서 열어 주세요' : '연결 안 됨'

  return <>
    <header className="site-header">
      <div className="header-inner">
        <div className="brand"><span className="brand-mark">LG</span><span>SmartCare <strong>AI</strong></span></div>
        <nav className="tabs" role="tablist" aria-label="시연 화면">
          <button type="button" role="tab" aria-selected={tab === 'sim'} onClick={() => setTab('sim')}>세탁기 시뮬레이터</button>
          <button type="button" role="tab" aria-selected={tab === 'chat'} onClick={() => setTab('chat')}>상담 챗봇</button>
        </nav>
      </div>
    </header>
    <main className="sim-main" hidden={tab !== 'sim'}>
      <div className="sim-layout">
      <div>
      <div className="intro">
        <h1>세탁기 시뮬레이터</h1>
        <p>세탁기와 코스를 선택하고 3D로 작동을 확인하세요.</p>
      </div>
      <div className="dashboard">
        <section className="viewer" aria-labelledby="model-name">
          <div className="viewer-heading">
            <div><h2 id="model-name">{model.name}</h2><p>{model.axis}</p></div>
            <button className="icon-button" type="button" onClick={() => setView(value => value + 1)} aria-label="시점 초기화" title="시점 초기화"><RotateCcw size={19} /></button>
          </div>
          <div className="stage">
            <SceneBoundary key={state.washer}>
              <Suspense fallback={<div className="canvas-note" role="status">3D 모델을 불러오는 중</div>}>
                <WasherScene state={state} view={view} />
              </Suspense>
            </SceneBoundary>
          </div>
          <div className="viewer-footer"><Mouse size={17} /><span>드래그로 회전</span><span className="divider" /><span>스크롤로 확대·축소</span></div>
        </section>
        <div className="controls">
          <section className="card" aria-labelledby="washer-heading">
            <h2 id="washer-heading">세탁기 종류</h2>
            <div className="models">
              {(Object.keys(models) as Washer[]).map(type => <button type="button" key={type}
                className="choice model-choice" aria-pressed={state.washer === type}
                disabled={active} onClick={() => dispatch({ type: 'washer', value: type })}>
                <WasherIcon type={type} />{models[type].name}
              </button>)}
            </div>
            <h2 id="course-heading" className="course-heading">작동 코스</h2>
            <div className="courses" role="group" aria-labelledby="course-heading">
              {(Object.keys(courses) as Course[]).map(course => {
                const Icon = courseIcons[course]
                return <button type="button" key={course} className="choice course-choice" aria-pressed={state.course === course}
                  disabled={active} onClick={() => dispatch({ type: 'course', value: course })}>
                  <Icon size={20} />{courses[course].label}
                </button>
              })}
            </div>
            <p className="course-hint">{courses[state.course].hint}</p>
          </section>
          <section className="card status-card" aria-labelledby="runtime-heading">
            <div className="status-heading"><h2 id="runtime-heading">남은 시간</h2><span className={'phase' + (active ? ' active' : '')} role="status">{phases[state.phase]}</span></div>
            <div className="clock" role="timer">{formatTime(seconds)}</div>
            <progress aria-label="남은 시간 비율" value={remainingPercent} max={100} />
            <button type="button" className="run-button" onClick={toggleOperation}>
              {active ? <Square size={18} /> : <Play size={18} />}
              {active ? '작동 정지' : state.phase === 'paused' ? '작동 재개' : '작동 시작'}
            </button>
          </section>
          <section className="card diagnosis" aria-labelledby="condition-heading">
            <div className="status-heading">
              <h2 id="condition-heading"><Activity size={19} /> 상태 시나리오</h2>
              <span className={abnormal ? 'condition abnormal' : 'condition'} role="status"><i />{abnormal ? '이상' : '정상'}</span>
            </div>
            <div className="select-wrap">
              <select aria-labelledby="condition-heading" value={state.condition}
                onChange={event => {
                  window.clearTimeout(displayTimer.current)
                  setAnomalyLabel('')
                  dispatch({ type: 'condition', value: event.target.value as Condition })
                }}>
                {Object.entries(conditions).map(([code, label]) => <option key={code} value={code}>{label}</option>)}
              </select>
              <ChevronDown size={15} aria-hidden="true" />
            </div>
            <p>버튼에 연결된 50초 시연 음원을 재생하고 선택 모델로 분석합니다.</p>
            {abnormal && anomalyLabel && <p>이상 유형: {anomalyLabel}</p>}
          </section>
          <section className="card board-card" aria-labelledby="board-heading">
            <div className="status-heading"><h2 id="board-heading">Arduino 보드 시연</h2><span className={'board-state ' + boardStatus} role="status">{boardLabel}</span></div>
            <p className="board-signal">마지막 수신: <strong>{lastSignal}</strong></p>
            {boardStatus === 'unsupported'
              ? <p>Web Serial은 Chrome 또는 Edge에서만 사용할 수 있습니다.</p>
              : <button type="button" className="board-button" disabled={boardConnecting || boardStatus === 'connected'} onClick={() => void connectAndStartDemo()}>{boardStatus === 'connected' ? '보드 연결됨' : boardConnecting ? '보드 연결 중…' : '보드 연결 · 시연 시작'}</button>}
            {boardError && <p role="alert">{boardError}</p>}
            <p>단축키: <kbd>1</kbd> 금속 충돌 · <kbd>2</kbd> 탈수 치우침 · <kbd>3</kbd> 덜덜 진동 · <kbd>4</kbd> 끽끽 마찰 · <kbd>5</kbd> 급수 쉬익 · <kbd>0</kbd> 리셋</p>
          </section>
          <AudioSettings delay={audioDelayMs} onDelayChange={setAudioDelayMs} />
        </div>
      </div>
      </div>
      <PhonePanel diag={diag} notify={!showWarning} chatUrl={phoneChat}
        onOpen={url => setPhoneChat(soundChatPath(url))} onHome={() => setPhoneChat(null)}
        onClear={() => { diagAbort.current?.abort(); setDiag(null) }} />
      </div>
    </main>
    {/* 상담 챗봇 탭: 상담 앱(8765)에서 고객이 직접 상담한다(UC1). 탭을 옮겨도 대화가 남도록 iframe은 숨기기만 한다.
        소리 알림 상담(UC2)은 시뮬레이터 오른쪽 아이폰에서 한다. */}
    <main className="consult" hidden={tab !== 'chat'}>
      <div className="intro"><h1>상담 챗봇</h1><p>세탁기 문제를 직접 물어보고, 해결되지 않으면 기사 방문을 신청해요.</p></div>
      <div className="consult-phone">
        <Iphone><iframe className="phone-chat" title="상담 챗봇" src={CONSULT_URL} allow="autoplay; fullscreen" /></Iphone>
      </div>
    </main>
    {/* 이상음: 세탁기 화면 경고창(채은님)을 먼저 보이고, 확인을 누르면 오른쪽 아이폰에 ThinQ 알림이 온다. 진단은 그동안 미리 진행한다. */}
    {showWarning && <AnomalyWarning label={anomalyLabel} onDismiss={() => setShowWarning(false)} />}
  </>
}
