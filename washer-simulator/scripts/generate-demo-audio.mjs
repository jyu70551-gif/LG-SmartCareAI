// Synthetic demonstration sounds. Does not overwrite existing audio files.
import { mkdir, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const rate = 44100
const output = fileURLToPath(new URL('../public/audio/', import.meta.url))
const tau = 2 * Math.PI

function wav(samples) {
  const data = Buffer.alloc(44 + samples.length * 2)
  data.write('RIFF', 0); data.writeUInt32LE(data.length - 8, 4); data.write('WAVEfmt ', 8)
  data.writeUInt32LE(16, 16); data.writeUInt16LE(1, 20); data.writeUInt16LE(1, 22)
  data.writeUInt32LE(rate, 24); data.writeUInt32LE(rate * 2, 28)
  data.writeUInt16LE(2, 32); data.writeUInt16LE(16, 34); data.write('data', 36)
  data.writeUInt32LE(samples.length * 2, 40)
  for (let i = 0; i < samples.length; i++) data.writeInt16LE(Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), 44 + i * 2)
  return data
}

function scale(samples, peak) {
  let max = 0
  for (const value of samples) max = Math.max(max, Math.abs(value))
  if (max > 0) for (let i = 0; i < samples.length; i++) samples[i] *= peak / max
  return samples
}

function normal() {
  const seconds = 12
  const samples = new Float32Array(rate * seconds)
  // All oscillators complete whole cycles within 12 seconds, avoiding a loop seam.
  const components = Array.from({ length: 28 }, (_, i) => ({
    cycles: 240 + ((i * 223 + i * i * 19) % 7300),
    phase: (i * 2.3999632297) % tau,
    amplitude: 1 / (1 + i * 0.22),
  }))
  for (let i = 0; i < samples.length; i++) {
    const position = i / samples.length
    const motor = Math.sin(tau * 636 * position) + 0.32 * Math.sin(tau * 1272 * position)
    let wash = 0
    for (const part of components) wash += part.amplitude * Math.sin(tau * part.cycles * position + part.phase)
    const motion = 0.70 + 0.30 * Math.sin(tau * 6 * position) ** 2
    samples[i] = 0.72 * motor + 0.10 * wash * motion
  }
  return scale(samples, 0.20)
}

function rinse() {
  const samples = new Float32Array(rate * 8)
  // Integer cycle counts keep the motor and water layers continuous at the loop boundary.
  const waterTones = Array.from({ length: 48 }, (_, i) => ({
    cycles: 1100 + ((i * 977 + i * i * 37) % 13500),
    phase: i * 2.3999632297,
  }))
  for (let i = 0; i < samples.length; i++) {
    const position = i / samples.length
    const motor = Math.sin(tau * 440 * position) + 0.23 * Math.sin(tau * 880 * position)
    let water = 0
    for (const tone of waterTones) water += Math.sin(tau * tone.cycles * position + tone.phase)
    const swish = 0.40 + 0.60 * (0.5 + 0.5 * Math.cos(tau * 9 * position)) ** 2
    samples[i] = 0.42 * motor + 0.14 * water * swish
  }
  return scale(samples, 0.20)
}

function spin() {
  const samples = new Float32Array(rate * 8)
  for (let i = 0; i < samples.length; i++) {
    const position = i / samples.length
    const pitch = tau * 1328 * position + 0.10 * Math.sin(tau * 144 * position)
    const motor = Math.sin(pitch) + 0.27 * Math.sin(2 * pitch) + 0.10 * Math.sin(3 * pitch)
    const drum = Math.sin(tau * 144 * position) + 0.34 * Math.sin(tau * 288 * position)
    const rotation = 0.91 + 0.09 * Math.cos(tau * 144 * position)
    samples[i] = 0.68 * motor * rotation + 0.30 * drum
  }
  return scale(samples, 0.20)
}

function coin() {
  const samples = new Float32Array(rate * 6)
  const hits = [0.12, 0.54, 1.04, 1.37, 1.92, 2.38, 2.72, 3.24, 3.79, 4.09, 4.65, 5.13, 5.52]
  for (let h = 0; h < hits.length; h++) {
    const start = Math.round(hits[h] * rate)
    const duration = Math.round(rate * 0.30)
    for (let j = 0; j < duration && start + j < samples.length; j++) {
      const t = j / rate
      const attack = Math.min(1, t / 0.003)
      const env = attack * Math.exp(-t * (19 + h % 4))
      const shift = h % 4 * 57
      samples[start + j] += env * (Math.sin(tau * (1760 + shift) * t) + 0.6 * Math.sin(tau * (2630 + shift) * t) + 0.28 * Math.sin(tau * (3970 + shift) * t))
    }
  }
  return scale(samples, 0.35)
}

function bearing() {
  const seconds = 7
  const samples = new Float32Array(rate * seconds)
  let seed = 18473, filtered = 0
  for (let i = 0; i < samples.length; i++) {
    const t = i / rate
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    const noise = seed / 2147483648 - 1
    filtered += 0.075 * (noise - filtered)
    const pulse = 0.40 + 0.60 * (0.5 + 0.5 * Math.sin(tau * 8.4 * t)) ** 4
    const fade = Math.min(1, t / 0.08, (seconds - t) / 0.18)
    samples[i] = fade * pulse * (filtered * 2.1 + 0.30 * Math.sin(tau * 173 * t) + 0.18 * Math.sin(tau * 347 * t))
  }
  return scale(samples, 0.35)
}

await mkdir(output, { recursive: true })
for (const [name, samples] of [
  ['normal.wav', normal()], ['rinse.wav', rinse()], ['spin.wav', spin()],
  ['coin.wav', coin()], ['bearing.wav', bearing()],
]) {
  const target = path.join(output, name)
  try { await writeFile(target, wav(samples), { flag: 'wx' }); console.log(`Created ${target}`) }
  catch (error) {
    if (error.code === 'EEXIST') console.warn(`Skipped existing file: ${target}`)
    else throw error
  }
}
