import { apiRequest, apiRequestAllPages, getApiBase } from '../../services/api'
import type { ApiRecording, ApiRecordingCapabilities, MeetingTemplate } from '../../types/api'

export function listRecordings(token: string, query?: string) {
  const trimmed = query?.trim()
  const path = trimmed ? `/recordings?q=${encodeURIComponent(trimmed)}` : '/recordings'
  return apiRequestAllPages<ApiRecording>(path, token).then((items) => ({ items }))
}

export function getRecordingCapabilities(token: string) {
  return apiRequest<ApiRecordingCapabilities>('/recordings/capabilities', token)
}

export function createRecording(token: string, title: string, sourceType: string) {
  return apiRequest<{ recording_id: string }>('/recordings', token, {
    method: 'POST',
    body: JSON.stringify({ title, source_type: sourceType }),
  })
}

export function deleteRecording(token: string, recordingId: string) {
  return apiRequest<{ deleted: boolean; recording_id: string }>(`/recordings/${recordingId}`, token, {
    method: 'DELETE',
  })
}

export function uploadRecordingAudio(
  token: string,
  recordingId: string,
  file: File,
  metadata?: Record<string, unknown>,
) {
  const body = new FormData()
  body.append('file', file, file.name)
  if (metadata && Object.keys(metadata).length > 0) {
    body.append('metadata', JSON.stringify(metadata))
  }
  return apiRequest(`/recordings/${recordingId}/audio`, token, { method: 'PUT', body })
}

export function updateRecordingMetadata(
  token: string,
  recordingId: string,
  patch: {
    title?: string
    speaker_names?: Record<string, string>
    notes?: string
    template?: MeetingTemplate
    action_items_done?: Record<string, boolean>
  },
) {
  return apiRequest<ApiRecording>(`/recordings/${recordingId}`, token, {
    method: 'PATCH',
    body: JSON.stringify(patch),
  })
}

export function processRecording(
  token: string,
  recordingId: string,
  options: {
    enableDiarization?: boolean
    language?: string
    keyterms?: string[]
    template?: MeetingTemplate
  } = {},
) {
  return apiRequest<{ job_id: string }>(`/recordings/${recordingId}/process`, token, {
    method: 'POST',
    body: JSON.stringify({
      enable_diarization: options.enableDiarization ?? true,
      language: options.language || undefined,
      keyterms: options.keyterms?.length ? options.keyterms : undefined,
      template: options.template || 'executive',
    }),
  })
}

export function generateRecordingMom(token: string, recordingId: string) {
  return apiRequest<ApiRecording>(`/recordings/${recordingId}/mom`, token, {
    method: 'POST',
  })
}

export function buildLiveTranscribeWsUrl(
  token: string,
  options: { language?: string; diarize?: boolean; keyterms?: string[] } = {},
) {
  const baseWs = getApiBase().replace(/^http:/i, 'ws:').replace(/^https:/i, 'wss:')
  const params = new URLSearchParams({
    token,
    diarize: String(options.diarize ?? true),
  })
  if (options.language) params.set('language', options.language)
  if (options.keyterms?.length) params.set('keyterms', options.keyterms.join(','))
  return `${baseWs}/recordings/live-transcribe?${params.toString()}`
}

export function ingestTextSource(
  token: string,
  payload: {
    title: string
    content: string
    source_type?: 'note' | 'document' | 'meeting_notes'
    template?: MeetingTemplate
    extract_memories?: boolean
  },
) {
  return apiRequest<{
    recording_id: string
    transcript_id: string
    job_id?: string
    memory_ids?: string[]
    source_type: string
    status: string
  }>('/sources/ingest', token, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function uploadDocumentSource(
  token: string,
  file: File,
  options: { title?: string; template?: MeetingTemplate; extract_memories?: boolean } = {},
) {
  const body = new FormData()
  body.append('file', file, file.name)
  if (options.title?.trim()) body.append('title', options.title.trim())
  body.append('template', options.template || 'executive')
  body.append('extract_memories', String(options.extract_memories ?? true))
  return apiRequest<{
    recording_id: string
    transcript_id: string
    job_id?: string
    memory_ids?: string[]
    source_type: string
    status: string
  }>('/sources/upload', token, { method: 'POST', body })
}
