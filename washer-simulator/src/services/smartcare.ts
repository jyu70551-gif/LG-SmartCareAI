import type { AnomalyType } from '../audio/mixer'

// 아두이노 이상 신호 → 소리 모델 진단(as_agent/sound_chat.py --serve, 이 PC에서만) → 알림 팝업 → 상담 챗봇(상담 앱)
// 진단은 smartcare_server 이벤트음 모델(CRNN)을 그대로 쓴다. 자세한 내용: docs/geonwoong-lee/05_uc2_sound_report.md
export const SMARTCARE_URL = 'http://127.0.0.1:8770'
// 상담 챗봇 = 상담 앱 (backend/web_app.py). 시뮬레이터의 '상담 챗봇' 탭에 그대로 띄운다. 소리 알림은 ?sound=<알림 ID>
export const CONSULT_URL = '/consult/'  // vite.config.ts 가 상담 앱(127.0.0.1:8765)으로 넘겨 준다 (같은 주소라 브라우저가 막지 않음)

// 소리 알림 챗봇(아이폰 목업 챗봇, 8770 chat_uc2_<알림 ID>.html)을 시뮬레이터 오른쪽 아이폰 안에 띄우는 주소.
// vite.config.ts 가 /sound/ 를 8770으로 넘겨 준다. ?embed 면 잠금화면·설명 없이 챗봇만 보인다.
export function soundChatPath(url: string) {
  return '/sound' + new URL(url).pathname + '?embed'
}

export type Diagnosis = {
  found: boolean
  title: string
  message: string
  model: string
  audio: string
  detected: { label: string; name: string; count: number; score: number }[]
  level?: string
  level_text?: string
  chat_url?: string
  consult_url?: string
}

export async function diagnose(sound: AnomalyType, signal?: AbortSignal): Promise<Diagnosis> {
  let response: Response
  try {
    response = await fetch(`${SMARTCARE_URL}/api/sim-diagnose`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sound }), signal,
    })
  } catch (error) {
    if ((error as Error).name === 'AbortError') throw error
    throw new Error('진단 서버에 연결하지 못했어요. as_agent에서 python sound_chat.py --serve 를 실행해 주세요.')
  }
  const body = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(body.error || '소리 진단에 실패했어요.')
  return body as Diagnosis
}
