import type { Course, Washer } from '../state/simulator'

export interface ArduinoService {
  connect(): Promise<void>
  start(washer: Washer, course: Course): Promise<void>
  stop(): Promise<void>
  disconnect(): Promise<void>
}
