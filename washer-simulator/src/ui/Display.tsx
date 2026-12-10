import { useEffect, useState } from 'react'
import './display.css'

export function App() {
  const [code, setCode] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    let timer: number | undefined

    async function refresh() {
      try {
        const response = await fetch('/api/display', { signal: controller.signal })
        if (response.ok) {
          const state = await response.json()
          if (!controller.signal.aborted && typeof state.code === 'string') setCode(state.code)
        }
      } catch {
        // Pick up the current code once the connection returns.
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(refresh, 500)
      }
    }

    void refresh()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [])

  return <main className="error-display" role="status">{code}</main>
}
