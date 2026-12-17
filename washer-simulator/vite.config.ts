import { defineConfig, type Connect, type Plugin, type ProxyOptions } from 'vite'
import react from '@vitejs/plugin-react'

// 상담 챗봇(상담 앱, backend/web_app.py 8765)과 소리 알림 챗봇(as_agent/sound_chat.py --serve 8770)을
// 시뮬레이터와 같은 주소로 연다. 다른 주소의 페이지를 iframe에 넣으면 브라우저 설정(추적 방지 등)에 따라 빈 화면이 될 수 있어서다.
// 상담 앱은 자기 주소에서 온 요청만 받으므로 Origin을 상담 앱 주소로 바꿔 넘긴다.
// 다른 포트에 띄운 상담 앱·소리 알림 챗봇을 붙여 볼 때는 환경변수로 바꾼다.
const CONSULT = process.env.SMARTCARE_CONSULT_URL ?? 'http://127.0.0.1:8765'
const SOUND = process.env.SMARTCARE_SOUND_URL ?? 'http://127.0.0.1:8770'
const toConsult: ProxyOptions = {
  target: CONSULT, changeOrigin: true, headers: { origin: CONSULT },
}
const toSound: ProxyOptions = { target: SOUND, changeOrigin: true }

// Check the sound routes before routing other /api requests to the consultation app.
const proxy = {
  '/sound/': { ...toSound, rewrite: (path: string) => path.replace(/^\/sound/, '') },
  '/api/sound-chat': toSound, '/api/sound-book': toSound, '/api/sim-diagnose': toSound,
  '/consult': { ...toConsult, rewrite: (path: string) => path.replace(/^\/consult\/?/, '/chat') },
  '/api': toConsult, '/app.js': toConsult, '/styles.css': toConsult, '/guides': toConsult, '/tech': toConsult,
  '/support-videos.json': toConsult,
}

function displayState(): Plugin {
  let code = ''
  const proxyPaths = Object.keys(proxy)
  const configure = ({ middlewares }: { middlewares: Connect.Server }) => {
    middlewares.use((request, response, next) => {
      const url = request.url ?? ''
      const { localAddress, remoteAddress } = request.socket
      const isLocal = localAddress === remoteAddress
      if (url !== '/api/display') {
        if (isLocal || !proxyPaths.some(path => url.startsWith(path))) return next()
        response.statusCode = 403
        return response.end()
      }

      response.setHeader('Cache-Control', 'no-store')
      if (request.method === 'GET') {
        response.setHeader('Content-Type', 'application/json')
        return response.end(JSON.stringify({ code }))
      }
      if (request.method !== 'PUT') {
        response.setHeader('Allow', 'GET, PUT')
        response.statusCode = 405
        return response.end()
      }
      if (!isLocal) {
        response.statusCode = 403
        return response.end()
      }
      const nextCode = request.headers['x-display-code']
      if (typeof nextCode !== 'string' || !/^[a-z0-9]{0,8}$/i.test(nextCode)) {
        response.statusCode = 400
        return response.end()
      }
      code = nextCode
      response.statusCode = 204
      response.end()
    })
  }

  return {
    name: 'washer-display-state',
    configureServer: configure,
    configurePreviewServer: configure,
  }
}

export default defineConfig({
  plugins: [react(), displayState()],
  server: { host: '0.0.0.0', port: 5173, strictPort: true, proxy },
  preview: { host: '0.0.0.0', port: 4173, strictPort: true },
})
