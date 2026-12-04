import { readFile } from 'node:fs/promises'
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { transformWithOxc } from 'vite'

test('normal and anomaly share the chosen output, and RESET cancels pending anomaly', async () => {
  let completeCoin
  const coin = new Promise(resolve => { completeCoin = resolve })
  const sources = []
  const contexts = []
  globalThis.fetch = async url => {
    if (url.endsWith('coin.wav')) await coin
    return { ok: true, arrayBuffer: async () => new ArrayBuffer(1) }
  }
  globalThis.AudioContext = class {
    state = 'running'
    destination = {}
    sink = ''
    constructor() { contexts.push(this) }
    async setSinkId(id) { this.sink = id }
    async decodeAudioData() { return {} }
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
  await mixer.playAnomaly('bearing')
  assert.equal(sources.length, 2)
  assert.equal(sources[0].destination, contexts[0].destination)
  assert.equal(sources[1].destination, contexts[0].destination)
  assert.equal(contexts[0].sink, 'bluetooth')
  mixer.stopAnomaly()
  assert.equal(sources[1].stopped, true)
  assert.equal(sources[0].stopped, false)
})
