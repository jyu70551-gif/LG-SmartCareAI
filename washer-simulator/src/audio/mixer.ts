import type { Course } from '../state/simulator'

export type AnomalyType = 'coin' | 'impact' | 'rattle' | 'squeak' | 'water'
type SinkAudioContext = AudioContext & { setSinkId?: (id: string) => Promise<void> }
const files: Record<Course | AnomalyType, string> = {
  wash: '/audio/normal.wav', rinse: '/audio/rinse.wav', spin: '/audio/spin.wav',
  coin: '/audio/metal_samsung_plus24_50s.wav', impact: '/audio/unbalance_bosch_plus24_50s.wav',
  rattle: '/audio/rattle_lg_plus24_50s.wav', squeak: '/audio/squeak_plus24_50s.wav',
  water: '/audio/water_plus24_50s.wav',
}
const anomalyVolume = 0.75
let context: SinkAudioContext | undefined
let normalSource: AudioBufferSourceNode | undefined
let anomalySource: AudioBufferSourceNode | undefined
let anomalyGeneration = 0
let normalGeneration = 0
const bufferCache = new Map<string, Promise<AudioBuffer | null>>()

function getContext(): SinkAudioContext { return context ??= new AudioContext() }
export function supportsOutputSelection() {
  return typeof AudioContext !== 'undefined' && 'setSinkId' in AudioContext.prototype && Boolean(navigator.mediaDevices?.enumerateDevices)
}
export async function setAudioOutput(deviceId: string) {
  const audio = getContext()
  if (!audio.setSinkId) throw new Error('Audio output selection is unavailable')
  await audio.setSinkId(deviceId)
}
async function resumeContext() { const audio = getContext(); if (audio.state !== 'running') await audio.resume(); return audio }
function loadBuffer(name: keyof typeof files) {
  const url = files[name]
  if (!bufferCache.has(url)) bufferCache.set(url, fetch(url).then(response => {
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`)
    return response.arrayBuffer()
  }).then(data => getContext().decodeAudioData(data)).catch(error => {
    console.warn(`Audio file could not be loaded: ${url}`, error); return null
  }))
  return bufferCache.get(url)!
}
export async function startNormal(course: Course = 'wash') {
  const generation = normalGeneration
  try {
    const audio = await resumeContext()
    if (normalSource) return
    const buffer = await loadBuffer(course)
    if (!buffer || normalSource || generation !== normalGeneration) return
    const source = audio.createBufferSource()
    source.buffer = buffer; source.loop = true; source.connect(audio.destination)
    normalSource = source
    source.onended = () => { if (normalSource === source) normalSource = undefined }
    source.start()
  } catch (error) { console.warn('Could not start normal audio.', error) }
}

export function stopNormal() {
  normalGeneration++
  if (!normalSource) return
  normalSource.onended = null
  try { normalSource.stop() } catch { /* already stopped */ }
  normalSource = undefined
}

export function stopAllAudio() {
  stopNormal()
  stopAnomaly()
}
export async function playAnomaly(type: AnomalyType, onEnded?: () => void) {
  stopAnomaly()
  const generation = anomalyGeneration
  try {
    const audio = await resumeContext(); const buffer = await loadBuffer(type)
    if (generation !== anomalyGeneration) return
    if (!buffer) { onEnded?.(); return }
    const source = audio.createBufferSource()
    const gain = audio.createGain()
    gain.gain.value = anomalyVolume
    source.buffer = buffer
    source.connect(gain)
    gain.connect(audio.destination)
    anomalySource = source
    source.onended = () => { if (anomalySource === source) { anomalySource = undefined; onEnded?.() } }
    source.start()
  } catch (error) { console.warn('Could not play anomaly audio.', error); if (generation === anomalyGeneration) onEnded?.() }
}
export function stopAnomaly() {
  anomalyGeneration++
  if (!anomalySource) return
  anomalySource.onended = null
  try { anomalySource.stop() } catch { /* already stopped */ }
  anomalySource = undefined
}
