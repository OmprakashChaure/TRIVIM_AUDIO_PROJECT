export type MeetingTemplate = 'executive' | 'one_on_one' | 'sales' | 'standup' | 'lecture'

export type ApiUser = {
  user_id: string
  email: string
  role: string
  external_processing_consent: boolean
}

export type ApiMemory = {
  memory_id: string
  memory_type: string
  title: string
  content: string
  summary: string
  topics: string[]
  entities?: string[]
  decisions?: string[]
  action_items?: string[]
  source: {
    recording_id: string | null
    transcript_id: string | null
    segment_ids: string[]
    start_time: number | null
    end_time: number | null
  }
  embedding_status: 'pending' | 'indexed' | 'failed'
  created_at: string
}

export type ApiMeetingMomActionItem = {
  owner: string
  task: string
  due: string
}

export type ApiMeetingMom = {
  title: string
  date: string
  agenda: string
  participants: string[]
  summary: string
  discussion_points: string[]
  decisions: string[]
  action_items: ApiMeetingMomActionItem[]
  next_steps: string[]
  ai_generated?: boolean
}

export type ApiRecordingMetadata = {
  speaker_names?: Record<string, string>
  notes?: string
  template?: MeetingTemplate
  action_items_done?: Record<string, boolean>
  mom?: ApiMeetingMom
  [key: string]: unknown
}

export type ApiRecording = {
  recording_id: string
  title: string
  source_type: string
  status: string
  started_at: string | null
  audio_uploaded_at: string | null
  audio_expires_at: string | null
  created_at: string
  duration_seconds: number | null
  has_audio?: boolean
  has_transcript?: boolean
  transcript_language?: string | null
  transcript_preview?: string | null
  audio_metadata: ApiRecordingMetadata
}

export type ApiTranscriptSegment = {
  segment_id: string
  text: string
  start_time: number
  end_time: number
  speaker_id: string | null
  confidence?: number | null
}

export type ApiTranscript = {
  transcript_id: string
  recording_id: string
  language: string | null
  processing_status: string
  full_text: string
  segments: ApiTranscriptSegment[]
  created_at: string
}

export type ApiRecordingCapabilities = {
  asr_provider: 'deepgram' | 'groq' | 'openai' | 'unconfigured'
  asr_configured: boolean
  asr_model: string | null
  language_mode: string
  smart_format: boolean
  diarization_supported: boolean
  llm_configured: boolean
}

export type ApiMessage = {
  message_id: string
  role: 'user' | 'assistant'
  content: string
  sources: Array<{ memory_id: string; recording_id: string | null; transcript_id: string | null }>
}

export type ApiUserProvider = {
  provider: 'groq' | 'google' | 'openai' | 'anthropic'
  selected: boolean
  enabled: boolean
  configured: boolean
  user_key_configured: boolean
  server_key_configured: boolean
  key_hint: string | null
  default_model: string
  selected_model: string | null
}

export type ApiUserSttProvider = {
  provider: 'deepgram' | 'groq' | 'openai'
  selected: boolean
  configured: boolean
  user_key_configured: boolean
  server_key_configured: boolean
  key_hint: string | null
  default_model: string
  selected_model: string | null
}
