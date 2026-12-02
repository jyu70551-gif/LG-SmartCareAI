import { Component, lazy, Suspense, useState, type ReactNode } from 'react'
import { Activity, ChevronDown, Droplets, Mouse, Play, RotateCcw, RotateCw, Square, Waves } from 'lucide-react'
import { courses, formatTime, useSimulator, type Course, type Washer } from '../state/simulator'

const WasherScene = lazy(() => import('../models/WasherScene'))
const courseIcons = { wash: Waves, rinse: Droplets, spin: RotateCw }
const models = {
  front: { name: '트롬 드럼', axis: '전면 투입 · 수평 회전축' },
  top: { name: '통돌이', axis: '상단 투입 · 수직 회전축' },
}
const phases = { idle: '대기 중', running: '작동 중', paused: '정지됨', done: '완료' }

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

export function App() {
  const { state, dispatch } = useSimulator()
  const [view, setView] = useState(0)
  const active = state.phase === 'running'
  const model = models[state.washer]
  const seconds = Math.ceil(state.remainingMs / 1000)
  const remainingPercent = state.remainingMs / (courses[state.course].seconds * 10)
  const abnormal = state.condition === 'abnormal'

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
            <button type="button" className="run-button" onClick={() => dispatch({ type: active ? 'stop' : 'start', now: performance.now() })}>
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
                onChange={event => dispatch({ type: 'condition', value: event.target.value === 'abnormal' ? 'abnormal' : 'normal' })}>
                <option value="normal">정상 시나리오</option>
                <option value="abnormal">이상 시나리오</option>
              </select>
              <ChevronDown size={15} aria-hidden="true" />
            </div>
            <p>시연용 수동 설정 · AI 추론 미연결</p>
          </section>
        </div>
      </div>
    </main>
  </>
}
