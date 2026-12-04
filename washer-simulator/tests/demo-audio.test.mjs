import { readFile } from 'node:fs/promises'
import { test } from 'node:test'
import assert from 'node:assert/strict'

test('demo WAVs are playable PCM with a smooth loop and mix headroom', async () => {
  const loops = ['normal', 'rinse', 'spin']
  const peaks = {}
  for (const name of [...loops, 'coin', 'bearing']) {
    const data = await readFile(new URL(`../public/audio/${name}.wav`, import.meta.url))
    assert.equal(data.toString('ascii', 0, 4), 'RIFF')
    assert.equal(data.toString('ascii', 8, 12), 'WAVE')
    assert.equal(data.readUInt16LE(20), 1)
    assert.equal(data.readUInt16LE(22), 1)
    assert.equal(data.readUInt32LE(24), 44100)
    assert.equal(data.readUInt16LE(34), 16)
    let peak = 0
    for (let i = 44; i < data.length; i += 2) peak = Math.max(peak, Math.abs(data.readInt16LE(i)))
    peaks[name] = peak / 32768
    assert.ok(peak > 100, `${name} is not silent`)
    if (loops.includes(name)) assert.ok(Math.abs(data.readInt16LE(44) - data.readInt16LE(data.length - 2)) < 1000, `${name} loop boundary`)
    console.log(`${name}: ${(data.length - 44) / 88200}s, peak ${(peak / 32768).toFixed(3)}`)
  }
  assert.ok(Math.max(...loops.map(name => peaks[name])) + Math.max(peaks.coin, peaks.bearing) < 1, 'combined peak stays below digital clipping')
})
