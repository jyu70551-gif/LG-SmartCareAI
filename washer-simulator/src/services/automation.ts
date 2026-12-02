import type { Condition, Course, Washer } from '../state/simulator'

export interface AutomationService {
  publishDiagnosis(event: { washer: Washer; course: Course; condition: Condition; detectedAt: string }): Promise<void>
}
