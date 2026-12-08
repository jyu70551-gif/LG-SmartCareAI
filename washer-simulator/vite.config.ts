import { defineConfig, type ProxyOptions } from 'vite'
import react from '@vitejs/plugin-react'

// 상담 챗봇(상담 앱, backend/web_app.py 8765)과 소리 알림 챗봇(as_agent/sound_chat.py --serve 8770)을
// 시뮬레이터와 같은 주소로 연다. 다른 주소의 페이지를 iframe에 넣으면 브라우저 설정(추적 방지 등)에 따라 빈 화면이 될 수 있어서다.
// 상담 앱은 자기 주소에서 온 요청만 받으므로 Origin을 상담 앱 주소로 바꿔 넘긴다.
const CONSULT = 'http://127.0.0.1:8765'
const SOUND = 'http://127.0.0.1:8770'
const toConsult: ProxyOptions = {
  target: CONSULT, changeOrigin: true, headers: { origin: CONSULT },
}
const toSound: ProxyOptions = { target: SOUND, changeOrigin: true }

export default defineConfig({
  plugins: [react()],
  server: {
    // 앞에 적은 것부터 맞춰 본다: 소리 알림 챗봇 경로를 상담 앱 /api 보다 먼저 둔다.
    proxy: {
      '/sound/': { ...toSound, rewrite: path => path.replace(/^\/sound/, '') },
      '/api/sound-chat': toSound, '/api/sound-book': toSound,
      '/consult': { ...toConsult, rewrite: path => path.replace(/^\/consult\/?/, '/chat') },
      // 상담 앱 화면이 절대 경로로 부르는 것들
      '/api': toConsult, '/app.js': toConsult, '/styles.css': toConsult, '/guides': toConsult, '/tech': toConsult,
      '/support-videos.json': toConsult,
    },
  },
})
