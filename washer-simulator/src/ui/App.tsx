import { Component, lazy, Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { Activity, ChevronDown, Droplets, Mouse, Play, RotateCcw, RotateCw, Square, Waves } from 'lucide-react'
import { courses, formatTime, useSimulator, type Course, type Washer } from '../state/simulator'
import { connectBoard, disconnectBoard, isWebSerialSupported, sendToBoard, type BoardStatus } from '../board/serial'
import { playAnomaly, setAudioOutput, startNormal, stopAllAudio, stopAnomaly, stopNormal, supportsOutputSelection } from '../audio/mixer'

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
    <input id="audio-delay" type="range" min="0" max="500" step="10" value={delay} onChange={event => onDelayChange(Number(event.target.value))} />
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
  const [audioDelayMs, setAudioDelayMs] = useState(0)
  const delayRef = useRef(audioDelayMs)
  delayRef.current = audioDelayMs
  const displayTimer = useRef<number | undefined>(undefined)
  const courseRef = useRef(state.course)
  courseRef.current = state.course
  const audioPaused = useRef(false)
  const active = state.phase === 'running'
  const model = models[state.washer]
  const seconds = Math.ceil(state.remainingMs / 1000)
  const remainingPercent = state.remainingMs / (courses[state.course].seconds * 10)
  const abnormal = state.condition === 'abnormal'

  useEffect(() => {
    if (state.phase === 'done') stopNormal()
  }, [state.phase])

  useEffect(() => {
    if (isWebSerialSupported()) setBoardStatus('disconnected')
    return () => { window.clearTimeout(displayTimer.current); void disconnectBoard() }
  }, [])

  const handleSignal = useCallback((rawLine: string) => {
    const line = rawLine.trim().toUpperCase()
    setLastSignal(line || '(빈 줄)')
    if (line === 'ANOMALY:COIN' || line === 'ANOMALY:BEARING') {
      const type = line === 'ANOMALY:COIN' ? 'coin' : 'bearing'
      if (!audioPaused.current) void playAnomaly(type)
      window.clearTimeout(displayTimer.current)
      const show = () => {
        setAnomalyLabel(type === 'coin' ? '동전·이물질' : '베어링')
        setShowWarning(true)
        dispatch({ type: 'condition', value: 'abnormal' })
      }
      if (delayRef.current === 0) show()
      else displayTimer.current = window.setTimeout(show, delayRef.current)
      void sendToBoard('LED:RED')
    } else if (line === 'RESET') {
      window.clearTimeout(displayTimer.current)
      stopAnomaly()
      setShowWarning(false)
      setAnomalyLabel('')
      dispatch({ type: 'condition', value: 'normal' })
      void sendToBoard('LED:OFF')
    } else {
      console.debug('Ignored board line:', rawLine)
    }
  }, [dispatch])

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return
      if (event.key === '1') handleSignal('ANOMALY:COIN')
      else if (event.key === '2') handleSignal('ANOMALY:BEARING')
      else if (event.key === '0') handleSignal('RESET')
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [handleSignal])

  const startOperation = () => {
    audioPaused.current = false
    dispatch({ type: 'start', now: performance.now() })
    void startNormal(courseRef.current)
  }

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
        <span className="header-tag">시뮬레이터</span>
      </div>
    </header>
    <main>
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
                onChange={event => { window.clearTimeout(displayTimer.current); setAnomalyLabel(''); dispatch({ type: 'condition', value: event.target.value === 'abnormal' ? 'abnormal' : 'normal' }) }}>
                <option value="normal">정상 시나리오</option>
                <option value="abnormal">이상 시나리오</option>
              </select>
              <ChevronDown size={15} aria-hidden="true" />
            </div>
            <p>시연용 수동 설정 · AI 추론 미연결</p>
            {abnormal && anomalyLabel && <p>이상 유형: {anomalyLabel}</p>}
          </section>
          <section className="card board-card" aria-labelledby="board-heading">
            <div className="status-heading"><h2 id="board-heading">Arduino 보드 시연</h2><span className={'board-state ' + boardStatus} role="status">{boardLabel}</span></div>
            <p className="board-signal">마지막 수신: <strong>{lastSignal}</strong></p>
            {boardStatus === 'unsupported'
              ? <p>Web Serial은 Chrome 또는 Edge에서만 사용할 수 있습니다.</p>
              : <button type="button" className="board-button" disabled={boardConnecting} onClick={() => void connectAndStartDemo()}>보드 연결 · 시연 시작</button>}
            {boardError && <p role="alert">{boardError}</p>}
            <p>개발용 단축키: <kbd>1</kbd> 동전 · <kbd>2</kbd> 베어링 · <kbd>0</kbd> 리셋</p>
          </section>
          <AudioSettings delay={audioDelayMs} onDelayChange={setAudioDelayMs} />
        </div>
      </div>
    </main>
    {showWarning && <AnomalyWarning label={anomalyLabel} onDismiss={() => setShowWarning(false)} />}
  </>
}
