export type BoardStatus = 'connected' | 'disconnected' | 'lost'

type SerialPortLike = {
  open(options: { baudRate: number }): Promise<void>
  close(): Promise<void>
  readable?: ReadableStream<Uint8Array>
  writable?: WritableStream<Uint8Array>
}
type SerialApi = EventTarget & { getPorts(): Promise<SerialPortLike[]>; requestPort(): Promise<SerialPortLike> }
declare global { interface Navigator { serial?: SerialApi } }

let port: SerialPortLike | undefined
let reader: ReadableStreamDefaultReader<Uint8Array> | undefined
let writer: WritableStreamDefaultWriter<Uint8Array> | undefined
let closing = false
let notifyStatus: ((status: BoardStatus) => void) | undefined
const onUsbDisconnect = () => void closeConnection(true)

export const isWebSerialSupported = () => Boolean(navigator.serial)

export async function connectBoard(onLine: (line: string) => void, onStatus?: (status: BoardStatus) => void) {
  if (!navigator.serial) throw new Error('Web Serial API is not available in this browser.')
  notifyStatus = onStatus
  if (port?.readable && port?.writable) return
  const ports = await navigator.serial.getPorts()
  port = ports[0] ?? await navigator.serial.requestPort()
  await port.open({ baudRate: 9600 })
  navigator.serial.addEventListener('disconnect', onUsbDisconnect)
  notifyStatus?.('connected')
  void readLines(onLine)
}

async function readLines(onLine: (line: string) => void) {
  if (!port?.readable) return
  let pending = ''
  const decoder = new TextDecoder()
  reader = port.readable.getReader()
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      pending += decoder.decode(value, { stream: true })
      const lines = pending.split(/\r?\n/)
      pending = lines.pop() ?? ''
      lines.forEach(line => onLine(line.trim()))
    }
  } catch (error) {
    if (!closing) console.warn('Board serial read stopped.', error)
  } finally {
    reader?.releaseLock(); reader = undefined
    if (!closing) await closeConnection(true)
  }
}

export async function sendToBoard(text: string) {
  if (!port?.writable) return
  writer ??= port.writable.getWriter()
  try { await writer.write(new TextEncoder().encode(`${text.replace(/[\r\n]+/g, '')}\n`)) }
  catch (error) { console.warn('Could not send command to board.', error); await closeConnection(true) }
}

export async function disconnectBoard() { await closeConnection(false) }

async function closeConnection(unexpected: boolean) {
  if (!port) return
  closing = true
  navigator.serial?.removeEventListener('disconnect', onUsbDisconnect)
  try { await reader?.cancel() } catch { /* already disconnected */ }
  try { writer?.releaseLock() } catch { /* already released */ }
  writer = undefined
  try { await port.close() } catch { /* unplugged ports cannot close */ }
  port = undefined; closing = false
  if (unexpected) notifyStatus?.('lost')
}
