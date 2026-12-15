import { readFile } from 'node:fs/promises'
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { transformWithOxc } from 'vite'

test('normal and anomaly share the chosen output, and RESET cancels pending anomaly', async () => {
  let completeCoin
  const coin = new Promise(resolve => { completeCoin = resolve })
  const sources = []
  const contexts = []
  const requests = []
  globalThis.fetch = async url => {
    requests.push(url)
    if (url.endsWith('metal_samsung_plus24_50s.wav')) await coin
    return { ok: true, arrayBuffer: async () => new ArrayBuffer(1) }
  }
  globalThis.AudioContext = class {
    state = 'running'
    destination = {}
    sink = ''
    constructor() { contexts.push(this) }
    async setSinkId(id) { this.sink = id }
    async decodeAudioData() { return {} }
    createGain() { return { gain: { value: 1 }, connect(destination) { this.destination = destination } } }
    createBufferSource() {
      const source = { loop: false, started: false, stopped: false, connect(destination) { this.destination = destination }, start() { this.started = true }, stop() { this.stopped = true } }
      sources.push(source)
      return source
    }
  }
  const input = await readFile(new URL('../src/audio/mixer.ts', import.meta.url), 'utf8')
  const { code: js } = await transformWithOxc(input, 'mixer.ts')
  const mixer = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`)
  await mixer.startNormal()
  assert.equal(sources.length, 1)
  assert.equal(sources[0].loop, true)
  await mixer.setAudioOutput('bluetooth')
  const pending = mixer.playAnomaly('coin')
  mixer.stopAnomaly()
  completeCoin()
  await pending
  assert.equal(sources.length, 1, 'reset prevents a pending anomaly from starting')
  await mixer.playAnomaly('impact')
  assert.equal(sources.length, 2)
  assert.equal(sources[0].destination, contexts[0].destination)
  assert.equal(sources[1].destination.destination, contexts[0].destination)
  assert.equal(sources[1].destination.gain.value, 0.75)
  assert.equal(contexts[0].sink, 'bluetooth')
  mixer.stopAnomaly()
  assert.equal(sources[1].stopped, true)
  assert.equal(sources[0].stopped, false)

  await mixer.playAnomaly('impact')
  mixer.stopAllAudio()
  assert.equal(sources[0].stopped, true)
  assert.equal(sources[2].stopped, true)

  const pendingNormal = mixer.startNormal()
  const pendingAnomaly = mixer.playAnomaly('coin')
  mixer.stopAllAudio()
  await Promise.all([pendingNormal, pendingAnomaly])
  assert.equal(sources.length, 3, 'stop prevents pending audio from starting')
  await mixer.startNormal()
  assert.equal(sources[3].started, true, 'normal audio can resume')
  await mixer.playAnomaly('coin')
  mixer.stopNormal()
  assert.equal(sources[3].stopped, true, 'course completion stops the normal loop')
  assert.equal(sources[4].stopped, false, 'the anomaly clip can finish playing')

  for (const course of ['rinse', 'spin']) {
    await mixer.startNormal(course)
    assert.equal(requests.at(-1), `/audio/${course}.wav`)
    assert.equal(sources.at(-1).loop, true)
    mixer.stopNormal()
  }
  for (const [type, filename] of Object.entries({coin: 'metal_samsung', impact: 'unbalance_bosch', rattle: 'rattle_lg', squeak: 'squeak', water: 'water'})) {
    let ended = false
    await mixer.playAnomaly(type, () => { ended = true })
    assert.ok(requests.includes(`/audio/${filename}_plus24_50s.wav`))
    sources.at(-1).onended()
    assert.equal(ended, true)
  }
})
