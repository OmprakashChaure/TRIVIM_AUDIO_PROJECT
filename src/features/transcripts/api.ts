import { apiRequest, downloadApiFile } from '../../services/api'
import type { ApiTranscript } from '../../types/api'

export function getRecordingTranscript(token: string, recordingId: string) {
  return apiRequest<ApiTranscript>(`/recordings/${recordingId}/transcript`, token)
}

export function downloadRecordingAudio(token: string, recordingId: string) {
  return downloadApiFile(`/recordings/${recordingId}/audio`, token)
}
