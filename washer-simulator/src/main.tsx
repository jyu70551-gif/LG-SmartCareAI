import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

async function mount() {
  const root = createRoot(document.getElementById('root')!)
  if (/^\/display\/?$/.test(window.location.pathname)) {
    const { App: Display } = await import('./ui/Display')
    root.render(<StrictMode><Display /></StrictMode>)
    return
  }

  const [{ App, SoundChatPreview }] = await Promise.all([import('./ui/App'), import('./ui/styles.css')])
  const scenario = new URLSearchParams(window.location.search).get('uc2')
  const preview = scenario && /^(?:coin|unbalance|inlet|live-\d{6}-coin)$/.test(scenario)
  root.render(<StrictMode>{preview ? <SoundChatPreview scenario={scenario} /> : <App />}</StrictMode>)
}

void mount()
