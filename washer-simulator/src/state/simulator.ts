import { useEffect, useReducer } from 'react'

export type Washer = 'top' | 'front'
export type Course = 'wash' | 'rinse' | 'spin'
export const conditions = {
  normal: '정상 시나리오',
  OE: 'OE · 배수 불량',
  IE: 'IE · 급수 불량',
  UE: 'UE · 탈수 중 세탁물 쏠림',
  S01: 'S01 · 금속 충돌음 (시연용)',
  S03: 'S03 · 덜덜 진동 (시연용)',
  S04: 'S04 · 끙끙 마찰음 (시연용)',
} as const

export type Condition = keyof typeof conditions

export const courses = {
  wash: { label: '세탁', hint: '저속 양방향 회전', seconds: 45, speed: 1.8 },
  rinse: { label: '헹굼', hint: '저속 단방향 회전', seconds: 30, speed: 2.8 },
  spin: { label: '탈수', hint: '고속 회전 · 미세 진동', seconds: 20, speed: 19 },
} as const

export type Simulator = {
  washer: Washer
  course: Course
  condition: Condition
  phase: 'idle' | 'running' | 'paused' | 'done'
  remainingMs: number
  deadline: number
}

export const formatTime = (seconds: number) =>
  [Math.floor(seconds / 60), seconds % 60].map(value => String(value).padStart(2, '0')).join(':')

export const displayErrorCode = (condition: Condition) => condition === 'normal' ? '' : condition

type Action =
  | { type: 'washer'; value: Washer }
  | { type: 'course'; value: Course }
  | { type: 'condition'; value: Condition }
  | { type: 'start' | 'stop' | 'tick'; now: number }

const initial: Simulator = {
  washer: 'front', course: 'wash', condition: 'normal', phase: 'idle',
  remainingMs: courses.wash.seconds * 1000, deadline: 0,
}

function reducer(state: Simulator, action: Action): Simulator {
  switch (action.type) {
    case 'washer':
      if (state.phase === 'running' || state.washer === action.value) return state
      return { ...state, washer: action.value, phase: 'idle', remainingMs: courses[state.course].seconds * 1000 }
    case 'course':
      if (state.phase === 'running' || state.course === action.value) return state
      return { ...state, course: action.value, phase: 'idle', remainingMs: courses[action.value].seconds * 1000 }
    case 'condition':
      return { ...state, condition: action.value }
    case 'start': {
      if (state.phase === 'running') return state
      const remainingMs = state.phase === 'done' ? courses[state.course].seconds * 1000 : state.remainingMs
      return { ...state, phase: 'running', remainingMs, deadline: action.now + remainingMs }
    }
    case 'stop':
    case 'tick': {
      if (state.phase !== 'running') return state
      const remainingMs = Math.max(0, state.deadline - action.now)
      const phase = remainingMs === 0 ? 'done' : action.type === 'stop' ? 'paused' : 'running'
      if (action.type === 'tick' && phase === 'running' && Math.ceil(remainingMs / 1000) === Math.ceil(state.remainingMs / 1000)) return state
      return { ...state, phase, remainingMs }
    }
  }
}

export function useSimulator() {
  const [state, dispatch] = useReducer(reducer, initial)
  useEffect(() => {
    if (state.phase !== 'running') return
    const timer = window.setInterval(() => dispatch({ type: 'tick', now: performance.now() }), 100)
    return () => window.clearInterval(timer)
  }, [state.phase])
  return { state, dispatch }
}
