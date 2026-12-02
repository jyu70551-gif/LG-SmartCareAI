import type { Condition, Course, Washer } from '../state/simulator'

export interface AudioService {
  play(selection: { washer: Washer; course: Course; condition: Condition }): Promise<void>
  stop(): void
}
