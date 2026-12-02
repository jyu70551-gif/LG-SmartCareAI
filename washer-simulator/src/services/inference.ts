import type { Condition, Course, Washer } from '../state/simulator'

export interface InferenceService {
  analyze(input: { audio: Blob; washer: Washer; course: Course }, signal?: AbortSignal): Promise<{
    condition: Condition
    confidence?: number
  }>
}
