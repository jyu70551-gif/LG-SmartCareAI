import { useEffect, useRef } from 'react'

export function usePublishDisplayCode(code: string) {
  const pending = useRef(Promise.resolve())

  useEffect(() => {
    let active = true
    let retry: number | undefined

    function publish() {
      // Keep updates in order when the operator changes the scenario quickly.
      pending.current = pending.current.then(async () => {
        if (!active) return
        try {
          const response = await fetch('/api/display', {
            method: 'PUT',
            headers: { 'X-Display-Code': code },
          })
          if (response.ok || response.status === 403) return
        } catch {
          // Retry while this is still the current scenario.
        }
        if (active) retry = window.setTimeout(publish, 1000)
      })
    }

    publish()
    return () => {
      active = false
      window.clearTimeout(retry)
    }
  }, [code])
}
