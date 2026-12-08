import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App, SoundChatPreview } from './ui/App'
import './ui/styles.css'

const scenario = new URLSearchParams(window.location.search).get('uc2')
const preview = scenario && /^(?:coin|unbalance|inlet|live-\d{6}-coin)$/.test(scenario)
createRoot(document.getElementById('root')!).render(
  <StrictMode>{preview ? <SoundChatPreview scenario={scenario} /> : <App />}</StrictMode>,
)
