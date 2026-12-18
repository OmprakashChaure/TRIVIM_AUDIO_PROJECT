import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  AudioLines,
  Bookmark,
  Check,
  ChevronDown,
  Clock3,
  FileText,
  Filter,
  Mic,
  Monitor,
  MoreHorizontal,
  Plus,
  Radio,
  Search,
  Send,
  Settings,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Wrench,
  X,
} from 'lucide-react'
import { Toast } from '../components/Toast'
import { TrivimLogo } from '../components/TrivimLogo'
import {
  approveAgentRun,
  createAgentRun,
  getAgentRun,
  getMyUsage,
  listAgentTools,
  type AgentPendingAction,
  type AgentToolUsed,
  type UsageSummary,
} from '../features/agents/api'
import { AuthForm } from '../features/auth/AuthForm'
import {
  authenticate,
  deleteMyLlmKey,
  deleteMySttKey,
  getCurrentUser,
  listMyLlmProviders,
  listMySttProviders,
  signOut as signOutApi,
  updateExternalConsent as updateConsentApi,
  updateMyLlmConfig,
  updateMySttConfig,
} from '../features/auth/api'
import { createConversation, listConversations, listMessages, sendQuestion } from '../features/chat/api'
import { createMemory, deleteMemory as deleteMemoryApi, listMemories, reindexMemory as reindexMemoryApi, updateMemory as updateMemoryApi } from '../features/memories/api'
import { searchMemories } from '../features/search/api'
import {
  buildLiveTranscribeWsUrl,
  createRecording,
  deleteRecording,
  getRecordingCapabilities,
  ingestTextSource,
  listRecordings,
  processRecording,
  updateRecordingMetadata,
  uploadDocumentSource,
  uploadRecordingAudio,
} from '../features/recordings/api'
import { MeetingDetailView } from '../features/recordings/MeetingDetailView'
import { formatTimestamp } from '../features/recordings/recap'
import { downloadRecordingAudio, getRecordingTranscript } from '../features/transcripts/api'
import { apiRequest, downloadApiFile } from '../services/api'
import { waitForJob } from '../services/jobs'
import type {
  ApiMeetingMom,
  ApiMemory,
  ApiMessage,
  ApiRecording,
  ApiRecordingCapabilities,
  ApiTranscriptSegment,
  ApiUser,
  ApiUserProvider,
  ApiUserSttProvider,
  MeetingTemplate,
} from '../types/api'
import '../styles/App.css'

type MainTab = 'meetings' | 'dictations' | 'settings'
type OverlayMode = 'none' | 'ask' | 'memories'
type CaptureSourceMode = 'mic' | 'call'

type Memory = {
  id: string
  title: string
  summary: string
  content: string
  category: string
  date: string
  source: string
  recordingId?: string | null
  decisions?: string[]
  action_items?: string[]
  topics?: string[]
  color: string
  embeddingStatus?: ApiMemory['embedding_status']
}

type Recording = {
  id: string
  title: string
  date: string
  dateGroup: string
  timeLabel: string
  duration: string
  durationShort: string
  status: 'Ready' | 'Uploaded' | 'Processing' | 'Failed' | 'Audio expired'
  kind: string
  entryType: 'dictation' | 'meeting'
  previewText?: string
  language?: string | null
  hasAudio?: boolean
  localSegments?: ApiTranscriptSegment[]
  speakerNames: Record<string, string>
  notes: string
  template: MeetingTemplate
  actionItemsDone: Record<string, boolean>
  mom?: ApiMeetingMom | null
}

type ChatMessage = {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: Memory[]
  toolsUsed?: AgentToolUsed[]
  recordingMatches?: Array<{ id: string; title: string; snippet: string }>
}

type BrowserSpeechResultItem = { transcript: string }
type BrowserSpeechResult = { isFinal: boolean; [index: number]: BrowserSpeechResultItem }
type BrowserSpeechEvent = { resultIndex: number; results: ArrayLike<BrowserSpeechResult> }
type BrowserSpeechRecognition = {
  continuous: boolean
  interimResults: boolean
  lang: string
  onresult: ((event: BrowserSpeechEvent) => void) | null
  onerror: (() => void) | null
  start: () => void
  stop: () => void
}

const LANGUAGE_OPTIONS = [
  { value: 'multi', label: 'Auto Multi-Language (EN / HI / Global)' },
  { value: 'en', label: 'English' },
  { value: 'en-IN', label: 'English (India)' },
  { value: 'hi', label: 'Hindi' },
  { value: 'es', label: 'Spanish' },
  { value: 'fr', label: 'French' },
  { value: 'de', label: 'German' },
  { value: 'ja', label: 'Japanese' },
]

const getSpeechRecognitionConstructor = (): (new () => BrowserSpeechRecognition) | null => {
  const win = window as unknown as {
    SpeechRecognition?: new () => BrowserSpeechRecognition
    webkitSpeechRecognition?: new () => BrowserSpeechRecognition
  }
  return win.SpeechRecognition || win.webkitSpeechRecognition || null
}

const readAudioDurationSeconds = (file: File): Promise<number | null> =>
  new Promise((resolve) => {
    const objectUrl = URL.createObjectURL(file)
    const audio = new Audio()
    const finish = (seconds: number | null) => {
      window.clearTimeout(timer)
      audio.src = ''
      URL.revokeObjectURL(objectUrl)
      resolve(seconds)
    }
    const timer = window.setTimeout(() => finish(null), 2500)
    audio.preload = 'metadata'
    audio.onloadedmetadata = () => {
      const dur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : null
      finish(dur)
    }
    audio.onerror = () => finish(null)
    audio.src = objectUrl
  })

const formatDateGroup = (isoDate: string) => {
  const date = new Date(isoDate)
  const now = new Date()
  if (date.toDateString() === now.toDateString()) return 'Today'
  return date.toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' })
}

const formatTimeOnly = (isoDate: string) =>
  new Date(isoDate).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })

const formatShortDuration = (seconds: number | null) => {
  if (!seconds || seconds <= 0) return '—'
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))}s`
  return `${Math.floor(seconds / 60)} min`
}

const initialMemories: Memory[] = [
  {
    id: 'm1',
    title: 'Q3 product launch priorities',
    summary: 'Focus the launch on onboarding, reliability, and customer feedback.',
    content:
      'In the product planning meeting, the team agreed to prioritize a simpler first-run onboarding flow, improve sync reliability before adding new integrations, and invite a small group of customers to test the launch build. Maya will share the revised timeline on Friday.',
    category: 'Work',
    date: 'Today, 10:24 AM',
    source: 'Product planning · 32 min',
    decisions: ['Prioritize onboarding flow and sync reliability before new integrations.'],
    action_items: ['Maya will share the revised timeline on Friday.', 'Invite early customers to test the launch build.'],
    color: 'lavender',
  },
  {
    id: 'm2',
    title: 'Notes from the design review',
    summary: 'Keep the navigation calm and make saved answers easy to revisit.',
    content:
      'The design review covered the memory library and assistant experience. The group preferred a quiet, low-distraction interface, clear source references under answers, and a way to save useful responses. Next step: test the sidebar labels with two users.',
    category: 'Work',
    date: 'Yesterday, 3:15 PM',
    source: 'Design review · 18 min',
    decisions: ['Keep navigation calm with clear source references under answers.'],
    action_items: ['Test navigation labels with two users this week.'],
    color: 'peach',
  },
  {
    id: 'm3',
    title: 'Weekend trip ideas',
    summary: 'A few quiet coastal places and a reminder to check train times.',
    content:
      'We talked about taking a weekend trip somewhere peaceful by the coast. Look into small stays near the water, check train schedules before booking, and keep the plan flexible in case the weather changes.',
    category: 'Personal',
    date: 'Dec 7, 6:40 PM',
    source: 'Personal note',
    color: 'mint',
  },
  {
    id: 'm4',
    title: 'Reading list: attention and focus',
    summary: 'Save the book recommendation and revisit the research paper.',
    content:
      'A colleague recommended reading about attention and deep work. Find the book they mentioned, revisit the paper on context switching, and share a short summary with the team next week.',
    category: 'Ideas',
    date: 'Dec 6, 11:05 AM',
    source: 'Coffee chat · 12 min',
    color: 'blue',
  },
]

const initialRecordings: Recording[] = [
  {
    id: 'r1',
    title: 'Q3 Product & Design Sync',
    date: 'Tue, Dec 8 · 5:51 PM',
    dateGroup: 'Tue, Dec 8',
    timeLabel: '5:51 PM',
    duration: '00:24',
    durationShort: '24s',
    status: 'Ready',
    kind: 'Meeting',
    entryType: 'meeting',
    previewText: 'Hi there, how’s everything been? We agreed to prioritize the onboarding flow and share the revised timeline on Friday.',
    language: 'en',
    speakerNames: { speaker_1: 'Alex', speaker_2: 'Maya' },
    notes: '',
    template: 'executive',
    actionItemsDone: {},
    localSegments: [
      { segment_id: '0', text: 'Hi there, how’s everything been?', start_time: 10, end_time: 12, speaker_id: 'speaker_1' },
      { segment_id: '1', text: 'All good! We agreed to prioritize the onboarding flow and sync reliability before launch.', start_time: 14, end_time: 18, speaker_id: 'speaker_2' },
      { segment_id: '2', text: 'Great, I will share the revised timeline on Friday so everyone can review.', start_time: 19, end_time: 23, speaker_id: 'speaker_2' },
    ],
  },
  {
    id: 'r2',
    title: 'Client Onboarding Check-in',
    date: 'Tue, Dec 8 · 11:50 AM',
    dateGroup: 'Tue, Dec 8',
    timeLabel: '11:50 AM',
    duration: '00:09',
    durationShort: '9s',
    status: 'Ready',
    kind: 'Meeting',
    entryType: 'meeting',
    previewText: 'Confirmed multi-language Deepgram support and scheduled follow-up demo for Thursday.',
    language: 'en',
    speakerNames: {},
    notes: '',
    template: 'sales',
    actionItemsDone: {},
    localSegments: [
      { segment_id: '0', text: 'Confirmed multi-language support works cleanly and scheduled our follow-up demo for Thursday.', start_time: 0, end_time: 8, speaker_id: 'speaker_1' },
    ],
  },
  {
    id: 'd1',
    title: 'Quick voice note',
    date: 'Tue, Dec 8 · 2:14 PM',
    dateGroup: 'Tue, Dec 8',
    timeLabel: '2:14 PM',
    duration: '00:09',
    durationShort: '9s',
    status: 'Ready',
    kind: 'Microphone',
    entryType: 'dictation',
    previewText: 'Hello. Remind me to send the updated deck before 4 PM.',
    language: 'en',
    speakerNames: {},
    notes: '',
    template: 'executive',
    actionItemsDone: {},
    localSegments: [
      { segment_id: '0', text: 'Hello. Remind me to send the updated deck before 4 PM.', start_time: 0, end_time: 8, speaker_id: null },
    ],
  },
]

const starterMessages: ChatMessage[] = [
  {
    id: 'welcome',
    role: 'assistant',
    content: 'Hi, I’m your Trivim AI assistant. Ask about any meeting, decision, or saved note and I’ll pull the matching quotes and details.',
  },
]

const initials = (email?: string) => email?.split('@')[0].slice(0, 2).toUpperCase() || 'AM'
const memoryCategory = (memoryType: string) => {
  if (memoryType === 'episodic' || memoryType === 'entity') return 'Work'
  if (memoryType === 'task' || memoryType === 'contextual') return 'Personal'
  return 'Ideas'
}
const memoryColor = (memoryType: string) => {
  if (memoryType === 'episodic' || memoryType === 'entity') return 'lavender'
  if (memoryType === 'task' || memoryType === 'contextual') return 'mint'
  return 'blue'
}
const mapApiMemory = (memory: ApiMemory): Memory => ({
  id: memory.memory_id,
  title: memory.title,
  summary: memory.summary || memory.content.slice(0, 120),
  content: memory.content,
  category: memoryCategory(memory.memory_type),
  date: new Date(memory.created_at).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }),
  source: memory.source.recording_id
    ? `Recording${memory.source.start_time === null ? '' : ` · ${formatTimestamp(memory.source.start_time)}${memory.source.end_time === null ? '' : `–${formatTimestamp(memory.source.end_time)}`}`}`
    : 'Personal note',
  recordingId: memory.source.recording_id,
  decisions: memory.decisions,
  action_items: memory.action_items,
  topics: memory.topics,
  color: memoryColor(memory.memory_type),
  embeddingStatus: memory.embedding_status,
})
const mapApiRecording = (recording: ApiRecording): Recording => {
  const meta = recording.audio_metadata || {}
  return {
    id: recording.recording_id,
    title: recording.title,
    date: new Date(recording.created_at).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }),
    dateGroup: formatDateGroup(recording.created_at),
    timeLabel: formatTimeOnly(recording.created_at),
    duration: recording.duration_seconds ? `${Math.floor(recording.duration_seconds / 60)} min` : '—',
    durationShort: formatShortDuration(recording.duration_seconds),
    status: ['completed', 'transcribed'].includes(recording.status)
      ? 'Ready'
      : recording.status === 'audio_expired'
        ? 'Audio expired'
      : ['queued', 'processing', 'transcribing', 'extracting'].includes(recording.status)
        ? 'Processing'
        : ['failed', 'indexing_failed'].includes(recording.status)
          ? 'Failed'
          : 'Uploaded',
    kind:
      recording.source_type === 'microphone'
        ? 'Microphone'
        : recording.source_type === 'upload'
          ? 'Audio upload'
          : 'Meeting',
    entryType:
      recording.source_type === 'microphone' || !['completed', 'transcribed'].includes(recording.status)
        ? 'dictation'
        : 'meeting',
    previewText: recording.transcript_preview || '',
    hasAudio: recording.has_audio,
    language: recording.transcript_language || null,
    speakerNames: meta.speaker_names && typeof meta.speaker_names === 'object' ? meta.speaker_names : {},
    notes: typeof meta.notes === 'string' ? meta.notes : '',
    template: (typeof meta.template === 'string' ? meta.template : 'executive') as MeetingTemplate,
    actionItemsDone: meta.action_items_done && typeof meta.action_items_done === 'object' ? meta.action_items_done : {},
    mom: meta.mom && typeof meta.mom === 'object' ? meta.mom : null,
  }
}
const mapApiMessage = (message: ApiMessage, memories: Memory[]): ChatMessage => ({
  id: message.message_id,
  role: message.role,
  content: message.content,
  sources: message.sources
    .map((source) => memories.find((memory) => memory.id === source.memory_id))
    .filter((memory): memory is Memory => Boolean(memory)),
})

const normalizeStoredRecordings = (items: Partial<Recording>[]): Recording[] =>
  items.map((item, index) => ({
    id: item.id || `stored-${index}`,
    title: item.title || 'Brief Note',
    date: item.date || 'Today',
    dateGroup: item.dateGroup || (item.date ? item.date.split('·')[0].trim() : 'Today'),
    timeLabel: item.timeLabel || (item.date && item.date.includes('·') ? item.date.split('·')[1].trim() : 'Just now'),
    duration: item.duration || '—',
    durationShort: item.durationShort || item.duration || '—',
    status: item.status || 'Uploaded',
    kind: item.kind || 'Microphone',
    entryType: item.entryType || (item.kind === 'Microphone' ? 'dictation' : 'meeting'),
    previewText: item.previewText,
    language: item.language ?? null,
    localSegments: item.localSegments,
    speakerNames: item.speakerNames || {},
    notes: item.notes || '',
    template: item.template || 'executive',
    actionItemsDone: item.actionItemsDone || {},
  }))

const readStored = <T,>(key: string, fallback: T): T => {
  const raw = localStorage.getItem(key)
  return raw ? (JSON.parse(raw) as T) : fallback
}

const withAudioStore = async <T,>(operation: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> => {
  const database = await new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('memo-audio', 1)
    request.onupgradeneeded = () => request.result.createObjectStore('recordings')
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error ?? new Error('Could not open local audio storage.'))
  })
  return new Promise<T>((resolve, reject) => {
    const transaction = database.transaction('recordings', 'readwrite')
    const request = operation(transaction.objectStore('recordings'))
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error ?? new Error('Local audio storage failed.'))
    transaction.oncomplete = () => database.close()
    transaction.onerror = () => {
      database.close()
      reject(transaction.error ?? new Error('Local audio storage transaction failed.'))
    }
  })
}

const saveAudio = (id: string, blob: Blob) => withAudioStore((store) => store.put(blob, id))
const loadAudio = (id: string) => withAudioStore<Blob | undefined>((store) => store.get(id))
const deleteAudio = (id: string) => withAudioStore((store) => store.delete(id))

type DesktopBridge = {
  getSession?: () => Promise<string | null>
  saveSession?: (token: string) => Promise<void>
  clearSession?: () => Promise<void>
}

const TOKEN_STORAGE_KEY = 'trivim-token'

const getDesktopBridge = (): DesktopBridge | undefined =>
  (window as Window & { memoDesktop?: DesktopBridge }).memoDesktop

const readSavedToken = (): string | null => {
  try {
    const saved =
      localStorage.getItem(TOKEN_STORAGE_KEY) ||
      localStorage.getItem('memo-token') ||
      sessionStorage.getItem('memo-token')
    if (saved) {
      localStorage.setItem(TOKEN_STORAGE_KEY, saved)
      return saved
    }
  } catch {
    // ignore storage errors
  }
  return null
}

const persistSavedToken = (token: string) => {
  try {
    localStorage.setItem(TOKEN_STORAGE_KEY, token)
    sessionStorage.removeItem('memo-token')
    localStorage.removeItem('memo-token')
  } catch {
    // ignore storage errors
  }
  void getDesktopBridge()?.saveSession?.(token).catch(() => undefined)
}

const clearSavedToken = () => {
  try {
    localStorage.removeItem(TOKEN_STORAGE_KEY)
    localStorage.removeItem('memo-token')
    sessionStorage.removeItem('memo-token')
  } catch {
    // ignore storage errors
  }
  void getDesktopBridge()?.clearSession?.().catch(() => undefined)
}

function App() {
  const [mainTab, setMainTab] = useState<MainTab>('meetings')
  const [overlayMode, setOverlayMode] = useState<OverlayMode>('none')
  const [accessToken, setAccessToken] = useState<string | null>(() => readSavedToken())
  const [apiUser, setApiUser] = useState<ApiUser | null>(null)
  const [externalConsent, setExternalConsent] = useState(false)
  const [authEmail, setAuthEmail] = useState('')
  const [authPassword, setAuthPassword] = useState('')
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login')
  const [authBusy, setAuthBusy] = useState(false)
  const [authError, setAuthError] = useState('')
  const [backendBusy, setBackendBusy] = useState(false)
  const [remoteSearchResults, setRemoteSearchResults] = useState<Memory[] | null>(null)
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [providerSettings, setProviderSettings] = useState<ApiUserProvider[]>([])
  const [selectedProvider, setSelectedProvider] = useState<ApiUserProvider['provider']>('groq')
  const [selectedModel, setSelectedModel] = useState('openai/gpt-oss-120b')
  const [providerEnabled, setProviderEnabled] = useState(true)
  const [providerApiKey, setProviderApiKey] = useState('')
  const [showProviderApiKey, setShowProviderApiKey] = useState(false)
  const [providerEditorOpen, setProviderEditorOpen] = useState(false)
  const [providerBusy, setProviderBusy] = useState(false)
  const [sttProviders, setSttProviders] = useState<ApiUserSttProvider[]>([])
  const [selectedSttProvider, setSelectedSttProvider] = useState<ApiUserSttProvider['provider']>('deepgram')
  const [selectedSttModel, setSelectedSttModel] = useState('nova-3')
  const [sttApiKey, setSttApiKey] = useState('')
  const [showSttApiKey, setShowSttApiKey] = useState(false)
  const [sttEditorOpen, setSttEditorOpen] = useState(false)
  const [sttBusy, setSttBusy] = useState(false)
  const [usageSummary, setUsageSummary] = useState<UsageSummary | null>(null)
  const [agentToolCount, setAgentToolCount] = useState(0)
  const [showImportNote, setShowImportNote] = useState(false)
  const [importTitle, setImportTitle] = useState('')
  const [importContent, setImportContent] = useState('')
  const [importFile, setImportFile] = useState<File | null>(null)
  const [importBusy, setImportBusy] = useState(false)
  const [askMode, setAskMode] = useState<'ask' | 'agent'>('ask')
  const [pendingApproval, setPendingApproval] = useState<{
    agentRunId: string
    conversationId: string | null
    action: AgentPendingAction
  } | null>(null)
  const [memories, setMemories] = useState<Memory[]>(() => readStored('memo-memories', initialMemories))
  const [recordings, setRecordings] = useState<Recording[]>(() => normalizeStoredRecordings(readStored('memo-recordings', initialRecordings)))
  const [messages, setMessages] = useState<ChatMessage[]>(() => readStored('memo-chat', starterMessages))
  const [query, setQuery] = useState('')
  const [searchText, setSearchText] = useState('')
  const [category, setCategory] = useState('All memories')
  const [sortNewest, setSortNewest] = useState(true)
  const [recording, setRecording] = useState(false)
  const [captureMode, setCaptureMode] = useState<CaptureSourceMode>('mic')
  const [recordSeconds, setRecordSeconds] = useState(0)
  const [liveSegments, setLiveSegments] = useState<ApiTranscriptSegment[]>([])
  const [liveInterimText, setLiveInterimText] = useState('')
  const [notice, setNotice] = useState('')
  const [editing, setEditing] = useState<Memory | null>(null)
  const [showNewMemory, setShowNewMemory] = useState(false)
  const [newTitle, setNewTitle] = useState('')
  const [newContent, setNewContent] = useState('')
  const [selectedRecordingId, setSelectedRecordingId] = useState<string | null>(null)
  const [transcriptText, setTranscriptText] = useState('')
  const [transcriptSegments, setTranscriptSegments] = useState<ApiTranscriptSegment[]>([])
  const [transcriptLanguage, setTranscriptLanguage] = useState<string | null>(null)
  const [diarizeEnabled, setDiarizeEnabled] = useState<boolean>(() => readStored('memo-diarize', true))
  const [selectedLanguage, setSelectedLanguage] = useState<string>(() => readStored('memo-language', 'multi'))
  const [keytermsText, setKeytermsText] = useState<string>(() => readStored('memo-keyterms', ''))
  const [asrCapabilities, setAsrCapabilities] = useState<ApiRecordingCapabilities | null>(null)
  const [recordingQuery, setRecordingQuery] = useState('')
  const [micError, setMicError] = useState('')
  const [audioUrl, setAudioUrl] = useState('')

  const mainTabRef = useRef(mainTab)
  const recordingRef = useRef(recording)
  const startRecordingRef = useRef<(mode?: CaptureSourceMode) => Promise<void>>(async () => {})
  const lastRightAltRef = useRef(0)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const liveWsRef = useRef<WebSocket | null>(null)
  const livePendingChunksRef = useRef<Blob[]>([])
  const liveAudioCtxRef = useRef<AudioContext | null>(null)
  const extraStreamsRef = useRef<MediaStream[]>([])
  const speechRef = useRef<BrowserSpeechRecognition | null>(null)
  const speechSegmentsRef = useRef<ApiTranscriptSegment[]>([])
  const speechInterimRef = useRef('')
  const chunksRef = useRef<Blob[]>([])
  const recordingStartedAt = useRef(0)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const searchInputRef = useRef<HTMLInputElement>(null)
  const focusSearchRequested = useRef(false)
  const chatEndRef = useRef<HTMLDivElement>(null)

  const parsedKeyterms = useMemo(
    () =>
      keytermsText
        .split(',')
        .map((t) => t.trim())
        .filter(Boolean)
        .slice(0, 30),
    [keytermsText],
  )

  const submitAuth = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setAuthBusy(true)
    setAuthError('')
    try {
      const session = await authenticate(authEmail, authPassword, authMode)
      persistSavedToken(session.access_token)
      setAccessToken(session.access_token)
      setApiUser(session.user)
      setExternalConsent(session.user.external_processing_consent)
      setAuthPassword('')
      setMainTab('meetings')
      setNotice(authMode === 'login' ? 'Signed in to Trivim.' : 'Account created and signed in.')
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Account request failed.'
      setAuthError(msg)
      setNotice(msg)
    } finally {
      setAuthBusy(false)
    }
  }

  const signOut = async () => {
    if (accessToken) {
      try {
        await signOutApi(accessToken)
      } catch {
        setNotice('Signed out of this device.')
      }
    }
    clearSavedToken()
    setAccessToken(null)
    setApiUser(null)
    setExternalConsent(false)
    setAsrCapabilities(null)
    setConversationId(null)
    setRemoteSearchResults(null)
    setProviderSettings([])
    setSttProviders([])
    setSelectedRecordingId(null)
    setAuthError('')
    setMemories(initialMemories)
    setRecordings(initialRecordings)
    setMessages(starterMessages)
    setNotice('Signed out.')
  }

  const refreshBackendLibrary = async (token: string) => {
    const [memoryPage, recordingPage] = await Promise.all([
      listMemories(token),
      listRecordings(token),
    ])
    setMemories(memoryPage.items.map(mapApiMemory))
    setRecordings(recordingPage.items.map(mapApiRecording))
  }

  const saveRecordingToBackend = async (
    title: string,
    file: File,
    sourceType: string,
    durationSeconds?: number | null,
  ) => {
    if (!accessToken) return
    setBackendBusy(true)
    try {
      const created = await createRecording(accessToken, title, sourceType)
      const metadata = durationSeconds && durationSeconds > 0 ? { duration_seconds: durationSeconds } : undefined
      await uploadRecordingAudio(accessToken, created.recording_id, file, metadata)
      if (externalConsent) {
        const processing = await processRecording(accessToken, created.recording_id, {
          enableDiarization: diarizeEnabled,
          language: selectedLanguage,
          keyterms: parsedKeyterms,
          template: 'executive',
        })
        const job = await waitForJob(processing.job_id, accessToken)
        const result = job.result as { extraction_skipped?: boolean } | null
        setNotice(
          result?.extraction_skipped
            ? 'Audio transcribed via Deepgram Nova-3 and saved.'
            : 'Audio transcribed and memories extracted.',
        )
      } else {
        setNotice('Audio uploaded. Enable consent in Settings (or inside the meeting) to transcribe.')
      }
      await refreshBackendLibrary(accessToken)
      if (sourceType === 'microphone' || !externalConsent) {
        setMainTab('dictations')
        setOverlayMode('none')
      } else {
        setMainTab('meetings')
        setOverlayMode('none')
      }
    } catch (error) {
      await refreshBackendLibrary(accessToken).catch(() => undefined)
      setMainTab('dictations')
      setOverlayMode('none')
      setNotice(error instanceof Error ? `Audio processing failed: ${error.message}` : 'Audio processing failed.')
    } finally {
      setBackendBusy(false)
    }
  }

  const transcribeExistingRecording = async (recordingItem: Recording) => {
    if (!accessToken) {
      setSelectedRecordingId(null)
      setMainTab('settings')
      return
    }
    setBackendBusy(true)
    try {
      if (!externalConsent) {
        const user = await updateConsentApi(accessToken, true)
        setApiUser(user)
        setExternalConsent(user.external_processing_consent)
      }
      const processing = await processRecording(accessToken, recordingItem.id, {
        enableDiarization: diarizeEnabled,
        language: selectedLanguage,
        keyterms: parsedKeyterms,
        template: recordingItem.template,
      })
      await waitForJob(processing.job_id, accessToken)
      await refreshBackendLibrary(accessToken)
      const transcript = await getRecordingTranscript(accessToken, recordingItem.id)
      setTranscriptText(transcript.full_text)
      setTranscriptSegments(transcript.segments || [])
      setTranscriptLanguage(transcript.language)
      setNotice('Transcript ready via Deepgram Nova-3.')
    } catch (error) {
      setNotice(error instanceof Error ? `Transcription failed: ${error.message}` : 'Transcription failed.')
    } finally {
      setBackendBusy(false)
    }
  }

  const saveRecordingMetadata = async (
    recordingId: string,
    patch: {
      title?: string
      speaker_names?: Record<string, string>
      notes?: string
      template?: MeetingTemplate
      action_items_done?: Record<string, boolean>
    },
  ) => {
    if (accessToken) {
      try {
        const updated = await updateRecordingMetadata(accessToken, recordingId, patch)
        const mapped = mapApiRecording(updated)
        setRecordings((current) => current.map((item) => (item.id === recordingId ? mapped : item)))
      } catch (error) {
        setNotice(error instanceof Error ? `Could not save changes: ${error.message}` : 'Could not save changes.')
      }
      return
    }
    setRecordings((current) =>
      current.map((item) =>
        item.id === recordingId
          ? {
              ...item,
              title: patch.title ?? item.title,
              speakerNames: patch.speaker_names ?? item.speakerNames,
              notes: patch.notes ?? item.notes,
              template: patch.template ?? item.template,
              actionItemsDone: patch.action_items_done ?? item.actionItemsDone,
            }
          : item,
      ),
    )
  }

  const updateExternalConsent = async (enabled: boolean) => {
    if (!accessToken) return
    try {
      const user = await updateConsentApi(accessToken, enabled)
      setApiUser(user)
      setExternalConsent(user.external_processing_consent)
      setNotice(enabled ? 'External AI processing consent enabled.' : 'External AI processing consent disabled.')
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not update privacy settings.')
    }
  }

  const defaultModelFor = (provider: ApiUserProvider['provider']) => {
    const found = providerSettings.find((item) => item.provider === provider)
    if (found?.selected_model) return found.selected_model
    if (found?.default_model) return found.default_model
    if (provider === 'google') return 'gemini-2.5-flash'
    if (provider === 'openai') return 'gpt-4o-mini'
    if (provider === 'anthropic') return 'claude-sonnet-4-5'
    return 'openai/gpt-oss-120b'
  }

  const selectProviderCard = (provider: ApiUserProvider['provider']) => {
    setSelectedProvider(provider)
    setSelectedModel(defaultModelFor(provider))
    setProviderApiKey('')
    setShowProviderApiKey(false)
    setProviderEnabled(true)
    setProviderEditorOpen(true)
  }

  const saveProviderSettings = async () => {
    if (!accessToken) return
    setProviderBusy(true)
    try {
      const providers = await updateMyLlmConfig(accessToken, {
        provider: selectedProvider,
        model: selectedModel.trim() || defaultModelFor(selectedProvider),
        api_key: providerApiKey.trim() || undefined,
        enabled: providerEnabled,
      })
      setProviderSettings(providers)
      setProviderApiKey('')
      setShowProviderApiKey(false)
      const capabilities = await getRecordingCapabilities(accessToken).catch(() => null)
      if (capabilities) setAsrCapabilities(capabilities)
      setNotice('AI provider and API key settings saved.')
    } catch (error) {
      setNotice(error instanceof Error ? `Provider settings failed: ${error.message}` : 'Provider settings failed.')
    } finally {
      setProviderBusy(false)
    }
  }

  const removeUserProviderKey = async (provider: ApiUserProvider['provider']) => {
    if (!accessToken) return
    setProviderBusy(true)
    try {
      const providers = await deleteMyLlmKey(accessToken, provider)
      setProviderSettings(providers)
      setProviderApiKey('')
      const capabilities = await getRecordingCapabilities(accessToken).catch(() => null)
      if (capabilities) setAsrCapabilities(capabilities)
      setNotice(`Removed saved API key for ${provider}.`)
    } catch (error) {
      setNotice(error instanceof Error ? `Could not remove API key: ${error.message}` : 'Could not remove API key.')
    } finally {
      setProviderBusy(false)
    }
  }

  const defaultSttModelFor = (provider: ApiUserSttProvider['provider']) => {
    const found = sttProviders.find((item) => item.provider === provider)
    if (found?.selected_model) return found.selected_model
    if (found?.default_model) return found.default_model
    if (provider === 'groq') return 'whisper-large-v3-turbo'
    if (provider === 'openai') return 'whisper-1'
    return 'nova-3'
  }

  const selectSttCard = (provider: ApiUserSttProvider['provider']) => {
    setSelectedSttProvider(provider)
    setSelectedSttModel(defaultSttModelFor(provider))
    setSttApiKey('')
    setShowSttApiKey(false)
    setSttEditorOpen(true)
  }

  const saveSttSettings = async () => {
    if (!accessToken) return
    setSttBusy(true)
    try {
      const updated = await updateMySttConfig(accessToken, {
        provider: selectedSttProvider,
        model: selectedSttModel.trim() || defaultSttModelFor(selectedSttProvider),
        api_key: sttApiKey.trim() || undefined,
      })
      setSttProviders(updated)
      setSttApiKey('')
      setShowSttApiKey(false)
      const capabilities = await getRecordingCapabilities(accessToken).catch(() => null)
      if (capabilities) setAsrCapabilities(capabilities)
      setNotice('Speech-to-text provider and API key saved.')
    } catch (error) {
      setNotice(error instanceof Error ? `STT settings failed: ${error.message}` : 'STT settings failed.')
    } finally {
      setSttBusy(false)
    }
  }

  const removeUserSttKey = async (provider: ApiUserSttProvider['provider']) => {
    if (!accessToken) return
    setSttBusy(true)
    try {
      const updated = await deleteMySttKey(accessToken, provider)
      setSttProviders(updated)
      setSttApiKey('')
      const capabilities = await getRecordingCapabilities(accessToken).catch(() => null)
      if (capabilities) setAsrCapabilities(capabilities)
      setNotice(`Removed saved STT API key for ${provider}.`)
    } catch (error) {
      setNotice(error instanceof Error ? `Could not remove STT API key: ${error.message}` : 'Could not remove STT API key.')
    } finally {
      setSttBusy(false)
    }
  }

  const clearData = async () => {
    if (accessToken) {
      if (!window.confirm('Delete your recordings, transcripts, memories, and conversations from the server? This cannot be undone.')) return
      setBackendBusy(true)
      try {
        const deletion = await apiRequest<{ job_id: string }>('/users/me/data', accessToken, { method: 'DELETE' })
        await waitForJob(deletion.job_id, accessToken)
        setMemories([])
        setRecordings([])
        setMessages(starterMessages)
        setConversationId(null)
        setSelectedRecordingId(null)
        setNotice('Your account data has been deleted from the server.')
      } catch (error) {
        setNotice(error instanceof Error ? `Data deletion failed: ${error.message}` : 'Data deletion failed.')
      } finally {
        setBackendBusy(false)
      }
      return
    }
    if (!window.confirm('Clear saved memories, recordings, and chat from this browser? This cannot be undone.')) return
    for (const key of ['memo-memories', 'memo-recordings', 'memo-chat']) localStorage.removeItem(key)
    const request = indexedDB.deleteDatabase('memo-audio')
    request.onsuccess = () => setNotice('Local browser data cleared.')
    request.onerror = () => setNotice('Could not clear audio data from this browser.')
    setMemories([])
    setRecordings([])
    setMessages(starterMessages)
    setSelectedRecordingId(null)
  }

  useEffect(() => {
    mainTabRef.current = mainTab
  }, [mainTab])
  useEffect(() => {
    recordingRef.current = recording
  }, [recording])
  useEffect(() => {
    localStorage.setItem('memo-diarize', JSON.stringify(diarizeEnabled))
  }, [diarizeEnabled])
  useEffect(() => {
    localStorage.setItem('memo-language', JSON.stringify(selectedLanguage))
  }, [selectedLanguage])
  useEffect(() => {
    localStorage.setItem('memo-keyterms', JSON.stringify(keytermsText))
  }, [keytermsText])
  useEffect(() => {
    if (accessToken) return
    localStorage.setItem('memo-memories', JSON.stringify(memories))
  }, [accessToken, memories])
  useEffect(() => {
    if (accessToken) return
    localStorage.setItem('memo-recordings', JSON.stringify(recordings))
  }, [accessToken, recordings])
  useEffect(() => {
    if (accessToken) return
    localStorage.setItem('memo-chat', JSON.stringify(messages))
  }, [accessToken, messages])

  useEffect(() => {
    if (accessToken) return
    const bridge = getDesktopBridge()
    if (!bridge?.getSession) return
    let active = true
    void bridge
      .getSession()
      .then((desktopToken) => {
        if (active && desktopToken) {
          persistSavedToken(desktopToken)
          setAccessToken(desktopToken)
        }
      })
      .catch(() => undefined)
    return () => {
      active = false
    }
  }, [accessToken])

  useEffect(() => {
    const handleUnauthorized = () => {
      clearSavedToken()
      setAccessToken(null)
      setApiUser(null)
      setExternalConsent(false)
      setAsrCapabilities(null)
      setConversationId(null)
      setRemoteSearchResults(null)
      setProviderSettings([])
      setSttProviders([])
      setSelectedRecordingId(null)
      setMemories(initialMemories)
      setRecordings(initialRecordings)
      setMessages(starterMessages)
      setAuthError('Your session expired or was revoked. Please sign in again.')
      setNotice('Your session expired. Sign in again to reconnect your account.')
    }
    window.addEventListener('memo:unauthorized', handleUnauthorized)
    return () => window.removeEventListener('memo:unauthorized', handleUnauthorized)
  }, [])

  useEffect(() => {
    if (!accessToken) return
    let active = true
    const loadWorkspace = async () => {
      try {
        const user = await getCurrentUser(accessToken)
        if (!active) return
        const [memoryPage, recordingPage] = await Promise.all([
          listMemories(accessToken),
          listRecordings(accessToken),
        ])
        if (!active) return
        const [conversations, capabilities, usage, toolsResp] = await Promise.all([
          listConversations(accessToken),
          getRecordingCapabilities(accessToken),
          getMyUsage(accessToken).catch(() => null),
          listAgentTools(accessToken).catch(() => ({ tools: [] })),
        ])
        if (!active) return
        const loadedMemories = memoryPage.items.map(mapApiMemory)
        setApiUser(user)
        setExternalConsent(user.external_processing_consent)
        setAsrCapabilities(capabilities)
        setUsageSummary(usage)
        setAgentToolCount(toolsResp.tools.length)
        setMemories(loadedMemories)
        setRecordings(recordingPage.items.map(mapApiRecording))
        const [providers, sttList] = await Promise.all([
          listMyLlmProviders(accessToken).catch(() => []),
          listMySttProviders(accessToken).catch(() => []),
        ])
        if (!active) return
        setProviderSettings(providers)
        const selected = providers.find((provider) => provider.selected)
        if (selected) {
          setSelectedProvider(selected.provider)
          setSelectedModel(selected.selected_model || selected.default_model || 'openai/gpt-oss-120b')
          setProviderEnabled(selected.enabled)
        }
        setSttProviders(sttList)
        const selectedStt = sttList.find((item) => item.selected)
        if (selectedStt) {
          setSelectedSttProvider(selectedStt.provider)
          setSelectedSttModel(selectedStt.selected_model || selectedStt.default_model || 'nova-3')
        }
        if (conversations.items.length) {
          const currentConversationId = conversations.items[0].conversation_id
          const savedMessages = await listMessages(accessToken, currentConversationId)
          if (!active) return
          setConversationId(currentConversationId)
          setMessages(savedMessages.map((message) => mapApiMessage(message, loadedMemories)))
        } else {
          setConversationId(null)
          setMessages(starterMessages)
        }
      } catch (error) {
        if (active) setNotice(error instanceof Error ? `Backend connection failed: ${error.message}` : 'Backend connection failed.')
      }
    }
    void loadWorkspace()
    return () => { active = false }
  }, [accessToken])

  useEffect(() => {
    if (!accessToken || !searchText.trim()) return
    let active = true
    const timeout = window.setTimeout(() => {
      void searchMemories(accessToken, searchText).then(({ results }) => {
        if (!active) return
        setRemoteSearchResults(results.map(mapApiMemory))
      }).catch((error: unknown) => {
        if (active) setNotice(error instanceof Error ? `Memory search failed: ${error.message}` : 'Memory search failed.')
      })
    }, 250)
    return () => {
      active = false
      window.clearTimeout(timeout)
    }
  }, [accessToken, searchText])
  useEffect(() => {
    if (!accessToken) return
    let active = true
    const timeout = window.setTimeout(() => {
      void listRecordings(accessToken, recordingQuery).then((page) => {
        if (!active) return
        setRecordings(page.items.map(mapApiRecording))
      }).catch(() => undefined)
    }, 250)
    return () => {
      active = false
      window.clearTimeout(timeout)
    }
  }, [accessToken, recordingQuery])
  useEffect(() => {
    if (!recording) return
    const timer = window.setInterval(() => setRecordSeconds((seconds) => seconds + 1), 1000)
    return () => window.clearInterval(timer)
  }, [recording])
  useEffect(() => {
    if (chatEndRef.current) chatEndRef.current.scrollIntoView({ behavior: 'smooth' })
  }, [messages, mainTab, overlayMode])
  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
  }, [audioUrl])
  useEffect(() => {
    if (!notice) return
    const timeout = window.setTimeout(() => setNotice(''), 3500)
    return () => window.clearTimeout(timeout)
  }, [notice])
  useEffect(() => {
    if (mainTab === 'meetings' && overlayMode === 'memories' && focusSearchRequested.current) {
      searchInputRef.current?.focus()
      focusSearchRequested.current = false
    }
  }, [mainTab, overlayMode])

  const filteredMemories = useMemo(() => {
    const sourceMemories = accessToken && remoteSearchResults !== null ? remoteSearchResults : memories
    const matches = sourceMemories.filter((memory) => {
      const matchesText = accessToken && remoteSearchResults !== null
        ? true
        : `${memory.title} ${memory.summary} ${memory.content}`.toLowerCase().includes(searchText.toLowerCase())
      const matchesCategory = category === 'All memories' || memory.category === category
      return matchesText && matchesCategory
    })
    return sortNewest ? matches : matches.slice().reverse()
  }, [accessToken, category, memories, remoteSearchResults, searchText, sortNewest])

  const groupByDate = (items: Recording[]) => {
    const groups: Array<{ label: string; items: Recording[] }> = []
    for (const item of items) {
      const existing = groups.find((group) => group.label === item.dateGroup)
      if (existing) {
        existing.items.push(item)
      } else {
        groups.push({ label: item.dateGroup, items: [item] })
      }
    }
    return groups
  }

  const dictationGroups = useMemo(() => {
    const q = recordingQuery.trim().toLowerCase()
    const matches = (item: Recording) =>
      !q || Boolean(accessToken) || `${item.title} ${item.previewText || ''}`.toLowerCase().includes(q)
    return groupByDate(recordings.filter(matches))
  }, [recordings, recordingQuery, accessToken])

  const formatDuration = (seconds: number) => `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`

  const startRecording = async (mode: CaptureSourceMode = 'mic') => {
    setMicError('')
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setMicError('Audio recording is not supported in this browser.')
      setNotice('Audio recording is not supported in this browser.')
      return
    }
    try {
      const micStream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const streamsToStop: MediaStream[] = [micStream]
      let recordStream = micStream

      if (mode === 'call' && navigator.mediaDevices.getDisplayMedia) {
        try {
          const displayStream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true })
          const displayAudioTracks = displayStream.getAudioTracks()
          if (displayAudioTracks.length > 0) {
            streamsToStop.push(displayStream)
            const audioCtx = new AudioContext()
            if (audioCtx.state === 'suspended') {
              await audioCtx.resume().catch(() => undefined)
            }
            liveAudioCtxRef.current = audioCtx
            const destination = audioCtx.createMediaStreamDestination()
            audioCtx.createMediaStreamSource(micStream).connect(destination)
            audioCtx.createMediaStreamSource(new MediaStream(displayAudioTracks)).connect(destination)
            recordStream = destination.stream
          } else {
            displayStream.getTracks().forEach((track) => track.stop())
            setNotice('System/tab audio was not shared; recording microphone only.')
          }
        } catch {
          setNotice('Screen/tab audio permission cancelled; recording microphone only.')
        }
      }
      extraStreamsRef.current = streamsToStop

      const preferredType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
          ? 'audio/webm'
          : undefined
      const mediaRecorder = preferredType
        ? new MediaRecorder(recordStream, { mimeType: preferredType })
        : new MediaRecorder(recordStream)

      chunksRef.current = []
      livePendingChunksRef.current = []
      speechSegmentsRef.current = []
      speechInterimRef.current = ''
      setLiveSegments([])
      setLiveInterimText('')
      setCaptureMode(mode)
      const startedAtMs = Date.now()

      const useDeepgramLive = Boolean(
        accessToken &&
          externalConsent &&
          asrCapabilities?.asr_provider === 'deepgram' &&
          asrCapabilities?.asr_configured,
      )

      if (useDeepgramLive && accessToken) {
        try {
          const wsUrl = buildLiveTranscribeWsUrl(accessToken, {
            language: selectedLanguage,
            diarize: diarizeEnabled,
            keyterms: parsedKeyterms,
          })
          const ws = new WebSocket(wsUrl)
          ws.onopen = () => {
            if (livePendingChunksRef.current.length > 0) {
              for (const pending of livePendingChunksRef.current) {
                if (ws.readyState === WebSocket.OPEN) ws.send(pending)
              }
              livePendingChunksRef.current = []
            }
          }
          ws.onmessage = (event) => {
            try {
              const data = JSON.parse(String(event.data)) as {
                type?: string
                is_final?: boolean
                text?: string
                speaker_id?: string | null
                start_time?: number
                end_time?: number
              }
              if (data.type !== 'transcript' || !data.text) return
              if (data.is_final) {
                const seg: ApiTranscriptSegment = {
                  segment_id: String(speechSegmentsRef.current.length),
                  text: data.text,
                  start_time: data.start_time ?? 0,
                  end_time: data.end_time ?? 0,
                  speaker_id: data.speaker_id ?? null,
                }
                speechSegmentsRef.current.push(seg)
                setLiveSegments([...speechSegmentsRef.current])
                setLiveInterimText('')
              } else {
                setLiveInterimText(data.text)
              }
            } catch {
              // ignore malformed live frame
            }
          }
          ws.onerror = () => undefined
          liveWsRef.current = ws
        } catch {
          liveWsRef.current = null
        }
      } else if (!accessToken) {
        const SpeechCtor = getSpeechRecognitionConstructor()
        if (SpeechCtor) {
          try {
            const recognition = new SpeechCtor()
            recognition.continuous = true
            recognition.interimResults = true
            recognition.lang = selectedLanguage === 'multi' ? navigator.language || 'en-US' : selectedLanguage
            recognition.onresult = (event) => {
              let interim = ''
              for (let i = event.resultIndex; i < event.results.length; i += 1) {
                const res = event.results[i]
                const text = res[0]?.transcript?.trim()
                if (!text) continue
                if (res.isFinal) {
                  const elapsedNow = Math.max(0, Math.round((Date.now() - startedAtMs) / 1000))
                  const prevEnd = speechSegmentsRef.current.length
                    ? speechSegmentsRef.current[speechSegmentsRef.current.length - 1].end_time
                    : 0
                  speechSegmentsRef.current.push({
                    segment_id: String(speechSegmentsRef.current.length),
                    text,
                    start_time: prevEnd,
                    end_time: Math.max(prevEnd + 1, elapsedNow),
                    speaker_id: mode === 'call' || mainTabRef.current === 'meetings' ? 'speaker_1' : null,
                  })
                  setLiveSegments([...speechSegmentsRef.current])
                } else {
                  interim += `${text} `
                }
              }
              speechInterimRef.current = interim.trim()
              setLiveInterimText(speechInterimRef.current)
            }
            recognition.onerror = () => undefined
            recognition.start()
            speechRef.current = recognition
          } catch {
            speechRef.current = null
          }
        }
      }

      mediaRecorder.ondataavailable = (event) => {
        if (!event.data.size) return
        chunksRef.current.push(event.data)
        const ws = liveWsRef.current
        if (!ws) return
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(event.data)
        } else if (ws.readyState === WebSocket.CONNECTING) {
          livePendingChunksRef.current.push(event.data)
        }
      }
      mediaRecorder.onstop = () => {
        try {
          if (liveWsRef.current?.readyState === WebSocket.OPEN) {
            liveWsRef.current.send(JSON.stringify({ type: 'CloseStream' }))
          }
          liveWsRef.current?.close()
        } catch {
          // ignore close errors
        }
        liveWsRef.current = null
        try {
          speechRef.current?.stop()
        } catch {
          // ignore stop errors
        }
        const recognitionLang = speechRef.current?.lang || selectedLanguage
        speechRef.current = null
        if (liveAudioCtxRef.current) {
          void liveAudioCtxRef.current.close().catch(() => undefined)
          liveAudioCtxRef.current = null
        }

        livePendingChunksRef.current = []
        const rawMime = mediaRecorder.mimeType && mediaRecorder.mimeType.startsWith('audio/')
          ? mediaRecorder.mimeType
          : 'audio/webm'
        const blob = new Blob(chunksRef.current, { type: rawMime })
        const elapsed = Math.max(1, Math.round((Date.now() - recordingStartedAt.current) / 1000))
        const timeLabel = new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
        const isMeetingMode = mode === 'call' || mainTabRef.current === 'meetings'
        const title = mode === 'call' ? `Online Call · ${timeLabel}` : isMeetingMode ? `Meeting Note · ${timeLabel}` : `Voice dictation · ${timeLabel}`
        const id = crypto.randomUUID()
        const finalSegments = [...speechSegmentsRef.current]
        if (speechInterimRef.current) {
          const prevEnd = finalSegments.length ? finalSegments[finalSegments.length - 1].end_time : 0
          finalSegments.push({
            segment_id: String(finalSegments.length),
            text: speechInterimRef.current,
            start_time: prevEnd,
            end_time: Math.max(prevEnd + 1, elapsed),
            speaker_id: isMeetingMode ? 'speaker_1' : null,
          })
        }
        const localText = finalSegments.map((seg) => seg.text).join(' ').trim()
        const item: Recording = {
          id,
          title,
          date: `Today · ${timeLabel}`,
          dateGroup: 'Today',
          timeLabel,
          duration: formatDuration(elapsed),
          durationShort: formatShortDuration(elapsed),
          status: localText ? 'Ready' : 'Uploaded',
          kind: mode === 'call' ? 'Call (Mic + Tab)' : isMeetingMode ? 'Meeting' : 'Microphone',
          entryType: isMeetingMode ? 'meeting' : 'dictation',
          previewText: localText,
          language: localText ? recognitionLang : null,
          localSegments: localText ? finalSegments : undefined,
          speakerNames: {},
          notes: '',
          template: 'executive',
          actionItemsDone: {},
        }
        if (blob.size < 64) {
          setNotice('No audio was captured. Speak or wait a moment before stopping.')
        } else if (accessToken) {
          const extension = blob.type.includes('ogg') ? 'ogg' : blob.type.includes('mp4') ? 'm4a' : 'webm'
          void saveRecordingToBackend(
            title,
            new File([blob], `voice-recording.${extension}`, { type: rawMime }),
            isMeetingMode ? 'upload' : 'microphone',
            elapsed,
          )
        } else {
          void saveAudio(id, blob).then(() => setRecordings((current) => [item, ...current])).catch((error: unknown) => {
            setNotice(error instanceof Error ? `Recording could not be saved: ${error.message}` : 'Recording could not be saved.')
          })
          setNotice(
            localText
              ? 'Transcribed locally and saved on this device.'
              : `Captured (${Math.max(1, Math.round(blob.size / 1024))} KB). Sign in with Deepgram in Settings for multi-language STT.`,
          )
        }
        setRecording(false)
        setRecordSeconds(0)
        setLiveInterimText('')
        extraStreamsRef.current.forEach((s) => s.getTracks().forEach((track) => track.stop()))
        extraStreamsRef.current = []
      }

      recorderRef.current = mediaRecorder
      mediaRecorder.start(250)
      recordingStartedAt.current = startedAtMs
      setRecording(true)
    } catch (error) {
      const raw = error instanceof Error ? error.message : 'Microphone permission was denied.'
      const msg = /denied|notallowed/i.test(raw)
        ? 'Microphone permission was denied. Check microphone access in browser/Windows Privacy settings.'
        : raw
      setMicError(msg)
      setNotice(msg)
    }
  }

  const stopRecording = () => {
    const rec = recorderRef.current
    if (rec?.state === 'recording') {
      try {
        rec.requestData()
      } catch {
        // ignore if unsupported before stop
      }
      rec.stop()
    }
  }

  useEffect(() => {
    startRecordingRef.current = startRecording
  })

  useEffect(() => {
    const handleShortcut = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        if (mainTabRef.current === 'meetings' && searchInputRef.current) {
          searchInputRef.current.focus()
        } else {
          focusSearchRequested.current = true
          setMainTab('meetings')
          setOverlayMode('memories')
          setSelectedRecordingId(null)
        }
      }
      if (event.code === 'AltRight') {
        const now = Date.now()
        if (now - lastRightAltRef.current < 420) {
          lastRightAltRef.current = 0
          if (recordingRef.current) {
            stopRecording()
          } else {
            void startRecordingRef.current('mic')
          }
        } else {
          lastRightAltRef.current = now
        }
      }
    }
    window.addEventListener('keydown', handleShortcut)
    return () => window.removeEventListener('keydown', handleShortcut)
  }, [])

  const removeRecording = async (id: string) => {
    if (accessToken) {
      if (!window.confirm('Delete this recording, its transcript, and its memories? This cannot be undone.')) return
      setBackendBusy(true)
      try {
        await deleteRecording(accessToken, id)
        setRecordings((current) => current.filter((item) => item.id !== id))
        setMemories((current) => current.filter((item) => item.recordingId !== id))
        if (selectedRecordingId === id) setSelectedRecordingId(null)
        setNotice('Recording and transcript deleted.')
      } catch (error) {
        setNotice(error instanceof Error ? `Could not delete recording: ${error.message}` : 'Could not delete recording.')
      } finally {
        setBackendBusy(false)
      }
      return
    }
    setRecordings((current) => current.filter((item) => item.id !== id))
    if (selectedRecordingId === id) setSelectedRecordingId(null)
    void deleteAudio(id).catch(() => undefined)
    setNotice('Recording removed.')
  }

  const uploadAudio = async (file: File) => {
    const hasAudioExtension = /\.(aac|flac|m4a|mp3|mp4|oga|ogg|opus|wav|webm)$/i.test(file.name)
    if (!file.type.startsWith('audio/') && file.type !== 'video/webm' && file.type !== 'video/mp4' && !hasAudioExtension) {
      setNotice('Choose an audio file in a supported browser format.')
      return
    }
    if (file.size > 100 * 1024 * 1024) {
      setNotice('Audio uploads must be smaller than 100 MB.')
      return
    }
    const id = crypto.randomUUID()
    const timeLabel = new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
    const detectedSeconds = await readAudioDurationSeconds(file)
    const item: Recording = {
      id,
      title: file.name.replace(/\.[^.]+$/, ''),
      date: `Today · ${timeLabel}`,
      dateGroup: 'Today',
      timeLabel,
      duration: detectedSeconds ? formatDuration(Math.round(detectedSeconds)) : '—',
      durationShort: formatShortDuration(detectedSeconds),
      status: 'Uploaded',
      kind: 'Audio upload',
      entryType: 'dictation',
      previewText: '',
      speakerNames: {},
      notes: '',
      template: 'executive',
      actionItemsDone: {},
    }
    if (accessToken) {
      await saveRecordingToBackend(item.title, file, 'upload', detectedSeconds)
      return
    }
    try {
      await saveAudio(id, file)
      setRecordings((current) => [item, ...current])
      setNotice(`${file.name} saved locally. Sign in & enable consent in Settings to transcribe with Deepgram.`)
      setMainTab('meetings')
      setOverlayMode('none')
    } catch (error) {
      setNotice(error instanceof Error ? `Audio could not be saved: ${error.message}` : 'Audio could not be saved.')
    }
  }

  const handleAgentDecision = async (decision: 'approve' | 'reject') => {
    if (!accessToken || !pendingApproval) return
    setBackendBusy(true)
    try {
      const res = await approveAgentRun(accessToken, pendingApproval.agentRunId, decision)
      setPendingApproval(null)
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: res.result,
          toolsUsed: res.tools_used,
        },
      ])
      if (decision === 'approve') {
        const refreshed = await listMemories(accessToken)
        setMemories(refreshed.items.map(mapApiMemory))
      }
      setNotice(decision === 'approve' ? 'Agent action approved and executed.' : 'Agent action cancelled.')
    } catch (error) {
      setNotice(error instanceof Error ? `Approval failed: ${error.message}` : 'Approval failed.')
    } finally {
      setBackendBusy(false)
    }
  }

  const submitQuestion = async (question: string) => {
    const trimmed = question.trim()
    if (!trimmed) return
    if (accessToken) {
      setQuery('')
      setMainTab('meetings')
      setOverlayMode('ask')
      setSelectedRecordingId(null)
      if (!externalConsent) {
        setNotice('Enable external AI processing consent in Settings before asking the connected AI provider.')
        return
      }
      setMessages((current) => [...current, { id: crypto.randomUUID(), role: 'user', content: trimmed }])
      if (askMode === 'agent') {
        setBackendBusy(true)
        try {
          const run = await createAgentRun(accessToken, trimmed, conversationId)
          setConversationId(run.conversation_id)
          for (let attempt = 0; attempt < 24; attempt += 1) {
            const status = await getAgentRun(accessToken, run.agent_run_id)
            if (status.status === 'awaiting_approval' && status.pending_action) {
              setPendingApproval({
                agentRunId: status.agent_run_id,
                conversationId: status.conversation_id ?? run.conversation_id,
                action: status.pending_action,
              })
              setMessages((current) => [
                ...current,
                {
                  id: status.agent_run_id,
                  role: 'assistant',
                  content: `Action \`${status.pending_action?.tool}\` requires your approval before running.`,
                  toolsUsed: status.tools_used,
                },
              ])
              return
            }
            if (status.status === 'completed') {
              setMessages((current) => [
                ...current,
                {
                  id: status.agent_run_id,
                  role: 'assistant',
                  content: status.result || 'Agent finished without output.',
                  toolsUsed: status.tools_used,
                },
              ])
              return
            }
            if (status.status === 'failed') {
              throw new Error(status.error?.message || 'Agent run failed.')
            }
            await new Promise((resolve) => window.setTimeout(resolve, 450))
          }
          throw new Error('Agent run timed out waiting for completion.')
        } catch (error) {
          setNotice(error instanceof Error ? `Agent run failed: ${error.message}` : 'Agent run failed.')
        } finally {
          setBackendBusy(false)
        }
        return
      }
      try {
        let currentConversationId = conversationId
        if (!currentConversationId) {
          const conversation = await createConversation(accessToken, trimmed.slice(0, 60))
          currentConversationId = conversation.conversation_id
          setConversationId(currentConversationId)
        }
        const answerRequest = await sendQuestion(accessToken, currentConversationId, trimmed)
        const answerJob = await waitForJob(answerRequest.job_id, accessToken)
        const result = answerJob.result as {
          message_id?: string
          content?: string
          sources?: ApiMessage['sources']
        } | null
        if (!result?.content) throw new Error('The answer job completed without returning an answer.')
        const assistant: ChatMessage = {
          id: result.message_id || crypto.randomUUID(),
          role: 'assistant',
          content: result.content,
          sources: (result.sources || [])
            .map((source) => memories.find((memory) => memory.id === source.memory_id))
            .filter((memory): memory is Memory => Boolean(memory)),
        }
        setMessages((current) => [...current, assistant])
      } catch (error) {
        setNotice(error instanceof Error ? `Answer generation failed: ${error.message}` : 'Answer generation failed.')
      }
      return
    }

    const words = trimmed.toLowerCase().split(/\W+/).filter((word) => word.length > 2)
    const rankedMemories = memories
      .map((memory) => {
        const haystack = `${memory.title} ${memory.summary} ${memory.content}`.toLowerCase()
        return { memory, score: words.reduce((score, word) => score + (haystack.includes(word) ? 1 : 0), 0) }
      })
      .filter((entry) => entry.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 3)
      .map((entry) => entry.memory)

    const recordingMatches = recordings
      .map((rec) => {
        const segText = rec.localSegments?.map((s) => s.text).join(' ') || ''
        const haystack = `${rec.title} ${rec.previewText || ''} ${segText}`.toLowerCase()
        const score = words.reduce((s, word) => s + (haystack.includes(word) ? 1 : 0), 0)
        return { rec, score, snippet: rec.previewText || segText.slice(0, 140) }
      })
      .filter((entry) => entry.score > 0 && entry.snippet)
      .sort((a, b) => b.score - a.score)
      .slice(0, 3)
      .map(({ rec, snippet }) => ({ id: rec.id, title: rec.title, snippet }))

    const sections: string[] = []
    if (rankedMemories.length) {
      sections.push(`From your saved notes:\n${rankedMemories.map((m) => `• ${m.title}: “${m.summary}”`).join('\n')}`)
    }
    if (recordingMatches.length) {
      sections.push(`From your meeting transcripts:\n${recordingMatches.map((r) => `• ${r.title}: “${r.snippet}”`).join('\n')}`)
    }
    const answer = sections.length
      ? `${sections.join('\n\n')}\n\n(Keyword search — configure GROQ_API_KEY on the backend for full AI answers.)`
      : 'I couldn’t find a matching note or transcript yet. Try different keywords or record a new meeting.'

    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: 'user', content: trimmed },
      { id: crypto.randomUUID(), role: 'assistant', content: answer, sources: rankedMemories, recordingMatches },
    ])
    setQuery('')
    setMainTab('meetings')
    setOverlayMode('ask')
    setSelectedRecordingId(null)
  }

  const saveMemory = async () => {
    if (!newTitle.trim() || !newContent.trim()) return
    if (accessToken) {
      try {
        const saved = await createMemory(accessToken, {
          title: newTitle.trim(),
          content: newContent.trim(),
          summary: newContent.trim().slice(0, 120),
          memory_type: 'contextual',
        })
        setMemories((current) => [mapApiMemory(saved), ...current])
        setNewTitle('')
        setNewContent('')
        setShowNewMemory(false)
        setNotice('Memory saved to your account.')
      } catch (error) {
        setNotice(error instanceof Error ? `Memory save failed: ${error.message}` : 'Memory save failed.')
      }
      return
    }
    const item: Memory = {
      id: crypto.randomUUID(),
      title: newTitle.trim(),
      summary: newContent.trim().slice(0, 120),
      content: newContent.trim(),
      category: 'Personal',
      date: `Today, ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`,
      source: 'Personal note',
      color: 'mint',
    }
    setMemories((current) => [item, ...current])
    setNewTitle('')
    setNewContent('')
    setShowNewMemory(false)
    setNotice('Memory saved to this browser.')
  }

  const saveEdit = async () => {
    if (!editing) return
    if (accessToken) {
      try {
        await updateMemoryApi(accessToken, editing.id, {
          title: editing.title,
          content: editing.content,
          summary: editing.summary,
        })
        setMemories((current) => current.map((memory) => memory.id === editing.id ? editing : memory))
        setEditing(null)
        setNotice('Memory updated in your account.')
      } catch (error) {
        setNotice(error instanceof Error ? `Memory update failed: ${error.message}` : 'Memory update failed.')
      }
      return
    }
    setMemories((current) => current.map((memory) => memory.id === editing.id ? editing : memory))
    setEditing(null)
    setNotice('Memory updated.')
  }

  const removeMemory = async (id: string) => {
    if (accessToken) {
      try {
        await deleteMemoryApi(accessToken, id)
        setMemories((current) => current.filter((memory) => memory.id !== id))
        setEditing(null)
        setNotice('Memory deleted from your account.')
      } catch (error) {
        setNotice(error instanceof Error ? `Memory deletion failed: ${error.message}` : 'Memory deletion failed.')
      }
      return
    }
    setMemories((current) => current.filter((memory) => memory.id !== id))
    setEditing(null)
    setNotice('Memory deleted from this browser.')
  }

  const retryMemoryIndex = async (memoryId: string) => {
    if (!accessToken) return
    setBackendBusy(true)
    try {
      const request = await reindexMemoryApi(accessToken, memoryId)
      await waitForJob(request.job_id, accessToken)
      await refreshBackendLibrary(accessToken)
      setNotice('Memory search index updated.')
    } catch (error) {
      setNotice(error instanceof Error ? `Memory indexing failed: ${error.message}` : 'Memory indexing failed.')
    } finally {
      setBackendBusy(false)
    }
  }

  const exportMemories = async () => {
    if (accessToken) {
      try {
        const exportJob = await apiRequest<{ export_id: string }>('/exports', accessToken, { method: 'POST' })
        await waitForJob(exportJob.export_id, accessToken)
        const file = await downloadApiFile(`/exports/${exportJob.export_id}/download`, accessToken)
        const url = URL.createObjectURL(file)
        const link = document.createElement('a')
        link.href = url
        link.download = 'trivim-user-data.zip'
        link.click()
        URL.revokeObjectURL(url)
        setNotice('Your account export has downloaded.')
      } catch (error) {
        setNotice(error instanceof Error ? `Export failed: ${error.message}` : 'Export failed.')
      }
      return
    }
    const data = JSON.stringify({ exported_at: new Date().toISOString(), memories, recordings }, null, 2)
    const url = URL.createObjectURL(new Blob([data], { type: 'application/json' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'trivim-workspace.json'
    link.click()
    URL.revokeObjectURL(url)
    setNotice('Workspace export downloaded.')
  }

  const openTranscript = async (recordingItem: Recording) => {
    setSelectedRecordingId(recordingItem.id)
    setTranscriptSegments([])
    setTranscriptLanguage(recordingItem.language ?? null)
    if (audioUrl) URL.revokeObjectURL(audioUrl)
    setAudioUrl('')
    if (accessToken) {
      if (recordingItem.hasAudio !== false) {
        try {
          const file = await downloadRecordingAudio(accessToken, recordingItem.id)
          setAudioUrl(URL.createObjectURL(file))
        } catch {
          // Audio may have expired after retention window
        }
      }
      try {
        const transcript = await getRecordingTranscript(accessToken, recordingItem.id)
        setTranscriptText(transcript.full_text)
        setTranscriptSegments(transcript.segments || [])
        setTranscriptLanguage(transcript.language)
      } catch {
        setTranscriptText('')
      }
      return
    }
    try {
      const blob = await loadAudio(recordingItem.id)
      if (blob) setAudioUrl(URL.createObjectURL(blob))
    } catch (error) {
      setNotice(error instanceof Error ? `Audio playback is unavailable: ${error.message}` : 'Audio playback is unavailable.')
    }
    if (recordingItem.status === 'Ready') {
      const text =
        recordingItem.previewText ||
        `Welcome, everyone. Today we’re reviewing ${recordingItem.title.toLowerCase()} and the next steps we agreed on.`
      setTranscriptText(text)
      if (recordingItem.localSegments?.length) {
        setTranscriptSegments(recordingItem.localSegments)
        setTranscriptLanguage(recordingItem.language || 'en')
      } else {
        setTranscriptSegments([
          {
            segment_id: '0',
            text,
            start_time: 0,
            end_time: 5,
            speaker_id: recordingItem.entryType === 'meeting' ? 'speaker_1' : null,
          },
        ])
        setTranscriptLanguage(recordingItem.language || 'en')
      }
    } else {
      setTranscriptText('')
    }
  }

  const activeRecording = useMemo(
    () => recordings.find((item) => item.id === selectedRecordingId) || null,
    [recordings, selectedRecordingId],
  )

  const heroPreviewRecording = useMemo(
    () => recordings.find((item) => item.status === 'Ready') || recordings[0] || null,
    [recordings],
  )

  const userInitials = initials(apiUser?.email)

  const providerStatusText = accessToken
    ? asrCapabilities?.asr_configured
      ? asrCapabilities.asr_provider === 'groq'
        ? 'Groq Whisper'
        : asrCapabilities.asr_provider === 'openai'
          ? 'OpenAI Whisper'
          : 'Deepgram Nova-3'
      : 'Setup API Key'
    : 'Local Workspace'

  const readyMeetingsCount = useMemo(
    () => recordings.filter((item) => item.entryType === 'meeting' && item.status === 'Ready').length,
    [recordings],
  )
  const meetingsCount = useMemo(
    () => recordings.filter((item) => item.entryType === 'meeting').length,
    [recordings],
  )

  if (!accessToken) {
    return (
      <div className="sky-shell auth-gate-shell">
        <div className="studio-ambient-bg" aria-hidden="true" />
        <main className="auth-split-container">
          <aside className="auth-showcase-panel" aria-label="Trivim overview">
            <div className="auth-gate-brand">
              <TrivimLogo size={42} />
              <span>
                <strong>Trivim</strong>
                <small>technology | touch | transformation</small>
              </span>
            </div>
            <h2 className="auth-showcase-headline">
              Precision meeting intelligence, built for your private workspace.
            </h2>
            <p className="auth-showcase-copy">
              Capture live calls, generate structured Minutes of Meeting, and query your personal memory vault with verifiable citations.
            </p>
            <ul className="auth-feature-list">
              <li>
                <span className="auth-feature-dot" />
                <span>Multi-provider STT (Deepgram Nova-3, Groq Whisper, OpenAI)</span>
              </li>
              <li>
                <span className="auth-feature-dot" />
                <span>Automatic Minutes of Meeting &amp; action-item extraction</span>
              </li>
              <li>
                <span className="auth-feature-dot" />
                <span>Private encrypted local storage &amp; hybrid RAG search</span>
              </li>
            </ul>
          </aside>
          <section className="auth-gate-card" aria-label="Sign in to Trivim">
            <h1>{authMode === 'login' ? 'Sign in to your workspace' : 'Create your Trivim account'}</h1>
            <p className="auth-gate-subtitle">
              Your transcripts, MoMs, and AI memories stay saved in your account until you delete them.
            </p>
            {authError && <p className="inline-error">{authError}</p>}
            <AuthForm
              email={authEmail}
              password={authPassword}
              mode={authMode}
              busy={authBusy}
              onEmailChange={setAuthEmail}
              onPasswordChange={setAuthPassword}
              onModeChange={() => {
                setAuthError('')
                setAuthMode((mode) => (mode === 'login' ? 'register' : 'login'))
              }}
              onSubmit={(event) => void submitAuth(event)}
            />
          </section>
        </main>
        {notice && <Toast message={notice} onDismiss={() => setNotice('')} />}
      </div>
    )
  }

  const activeSectionTitle = selectedRecordingId
    ? activeRecording?.title || 'Meeting Details'
    : overlayMode === 'ask'
      ? 'Ask Trivim AI'
      : overlayMode === 'memories'
        ? 'Memory Vault'
        : mainTab === 'dictations'
          ? 'Voice Dictations'
          : mainTab === 'settings'
            ? 'Settings & Providers'
            : 'Meetings Workspace'

  return (
    <div className="sky-shell trivim-shell">
      <div className="studio-ambient-bg" aria-hidden="true" />

      <aside className="trivim-rail" aria-label="Primary sidebar">
        <div className="rail-brand-block">
          <div className="rail-brand-mark">
            <TrivimLogo size={32} />
          </div>
          <div className="rail-brand-copy">
            <span className="brand-wordmark">Trivim</span>
            <small>Technology · Touch · Transformation</small>
          </div>
        </div>

        <nav className="rail-nav" aria-label="Primary navigation">
          <button
            type="button"
            className={`rail-nav-item ${mainTab === 'meetings' && overlayMode === 'none' && !selectedRecordingId ? 'active' : ''}`}
            onClick={() => {
              setSelectedRecordingId(null)
              setMainTab('meetings')
              setOverlayMode('none')
            }}
          >
            <AudioLines size={16} strokeWidth={2} />
            <span className="rail-nav-label">Meetings</span>
            <span className="rail-nav-badge">{meetingsCount}</span>
          </button>

          <button
            type="button"
            className={`rail-nav-item ${mainTab === 'dictations' && !selectedRecordingId ? 'active' : ''}`}
            onClick={() => {
              setSelectedRecordingId(null)
              setMainTab('dictations')
              setOverlayMode('none')
            }}
          >
            <Mic size={16} strokeWidth={2} />
            <span className="rail-nav-label">Dictations</span>
            <span className="rail-nav-badge">{recordings.length}</span>
          </button>

          <button
            type="button"
            className={`rail-nav-item ${mainTab === 'meetings' && overlayMode === 'memories' && !selectedRecordingId ? 'active' : ''}`}
            onClick={() => {
              setSelectedRecordingId(null)
              setMainTab('meetings')
              setOverlayMode('memories')
            }}
          >
            <Bookmark size={16} strokeWidth={2} />
            <span className="rail-nav-label">Memories ({memories.length})</span>
          </button>

          <button
            type="button"
            className={`rail-nav-item ${mainTab === 'meetings' && overlayMode === 'ask' && !selectedRecordingId ? 'active' : ''}`}
            onClick={() => {
              setSelectedRecordingId(null)
              setMainTab('meetings')
              setOverlayMode('ask')
            }}
          >
            <Sparkles size={16} strokeWidth={2} />
            <span className="rail-nav-label">Ask Anything</span>
          </button>

          <button
            type="button"
            className={`rail-nav-item ${mainTab === 'settings' && !selectedRecordingId ? 'active' : ''}`}
            onClick={() => {
              setSelectedRecordingId(null)
              setMainTab('settings')
              setOverlayMode('none')
            }}
          >
            <Settings size={16} strokeWidth={2} />
            <span className="rail-nav-label">Settings</span>
          </button>
        </nav>

        <div className={`rail-capture-card ${recording ? 'is-recording' : ''}`}>
          <div className="rail-capture-top">
            <span className="rail-capture-status">
              <span className={`rail-status-dot ${recording ? 'live' : ''}`} />
              {recording ? `Recording · ${formatDuration(recordSeconds)}` : 'Quick Capture'}
            </span>
            <span className="rail-shortcut-hint">Right Alt ×2</span>
          </div>
          {recording ? (
            <>
              <div className="live-wave-bars rail-waves" aria-hidden="true">
                <span /><span /><span /><span /><span />
              </div>
              <button type="button" className="danger-solid-pill rail-capture-btn" onClick={stopRecording}>
                <Square size={12} fill="currentColor" /> Stop Capture
              </button>
            </>
          ) : (
            <button
              type="button"
              className="rail-capture-btn"
              onClick={() => void startRecording('mic')}
            >
              <Mic size={14} /> Start Quick Capture
            </button>
          )}
        </div>

        <button
          type="button"
          className="rail-user-footer"
          onClick={() => {
            setSelectedRecordingId(null)
            setMainTab('settings')
            setOverlayMode('none')
          }}
        >
          <span className="rail-user-avatar">{userInitials}</span>
          <span className="rail-user-meta">
            <strong>{apiUser?.email || 'Trivim Account'}</strong>
            <small>{providerStatusText}</small>
          </span>
        </button>
      </aside>

      <div className="trivim-workspace-col">
        <header className="studio-topbar">
          <div className="studio-topbar-left">
            <span className="studio-breadcrumb">Trivim Studio</span>
            <h2 className="studio-page-title">{activeSectionTitle}</h2>
          </div>
          <div className="studio-topbar-actions">
            <span className="studio-provider-chip">
              <ShieldCheck size={13} />
              <span>{providerStatusText}</span>
            </span>
            {accessToken && (
              <button
                type="button"
                className="soft-pill-button compact"
                onClick={() => setShowImportNote(true)}
              >
                <Plus size={13} /> Import Note
              </button>
            )}
            <button
              type="button"
              className="orange-top-pill"
              onClick={() => {
                setSelectedRecordingId(null)
                setMainTab('meetings')
                setOverlayMode((current) => (current === 'memories' ? 'none' : 'memories'))
              }}
            >
              Memory Library ({memories.length})
            </button>
          </div>
        </header>

        <input
          ref={fileInputRef}
          type="file"
          accept="audio/*,.aac,.flac,.m4a,.mp3,.mp4,.oga,.ogg,.opus,.wav,.webm"
          hidden
          onChange={(event) => {
            const file = event.target.files?.[0]
            if (file) void uploadAudio(file)
            event.currentTarget.value = ''
          }}
        />

        <main className="sky-container studio-canvas">
          {!selectedRecordingId && mainTab === 'meetings' && overlayMode === 'none' && (
            <section className="studio-hero-grid" aria-label="Workspace capture controls">
              <div className="studio-capture-deck">
                <div className="studio-deck-head">
                  <span className="trivim-brand-kicker">Audio Intelligence Console</span>
                  <h1>
                    {recording
                      ? `Listening (${captureMode === 'call' ? 'Mic + Tab Audio' : 'Microphone'})…`
                      : 'Capture every meeting with speaker clarity.'}
                  </h1>
                  <p>
                    {recording
                      ? `Recording ${formatDuration(recordSeconds)} — live captions update in real time.`
                      : 'Record your microphone, capture system calls, or upload audio for multi-language transcripts and MoM.'}
                  </p>
                </div>

                <div className="capture-button-group">
                  {!recording ? (
                    <>
                      <button type="button" className="studio-primary-btn" onClick={() => void startRecording('mic')}>
                        <Mic size={14} /> Record Mic
                      </button>
                      <button
                        type="button"
                        className="studio-ghost-btn"
                        onClick={() => void startRecording('call')}
                        title="Record both your microphone and a Zoom, Google Meet, or Teams browser tab"
                      >
                        <Monitor size={14} /> Record Call
                      </button>
                      <button
                        type="button"
                        className="studio-ghost-btn"
                        onClick={() => fileInputRef.current?.click()}
                      >
                        <Upload size={14} /> Upload
                      </button>
                    </>
                  ) : (
                    <button type="button" className="danger-solid-pill" onClick={stopRecording}>
                      <Square size={12} fill="currentColor" /> Stop · {formatDuration(recordSeconds)}
                    </button>
                  )}
                </div>

                <div className="capture-options-strip studio-options-dark">
                  <select
                    value={selectedLanguage}
                    onChange={(event) => setSelectedLanguage(event.target.value)}
                    aria-label="Transcription language"
                  >
                    {LANGUAGE_OPTIONS.map((lang) => (
                      <option key={lang.value} value={lang.value}>
                        {lang.label}
                      </option>
                    ))}
                  </select>
                  <label className="inline-check-pill">
                    <input
                      type="checkbox"
                      checked={diarizeEnabled}
                      onChange={(event) => setDiarizeEnabled(event.target.checked)}
                    />
                    <span>Separate speakers</span>
                  </label>
                  <input
                    className="keyterms-mini-input"
                    value={keytermsText}
                    onChange={(event) => setKeytermsText(event.target.value)}
                    placeholder="Boost names/terms (comma-separated)"
                    title="Boost accuracy for people, company, or product names in Deepgram Nova-3"
                  />
                </div>
                {micError && <p className="inline-error">{micError}</p>}
              </div>

              {recording ? (
                <div className="studio-pulse-card live-stream-panel" aria-live="polite">
                  <div className="live-stream-head">
                    <span className="live-badge">
                      <Radio size={12} /> LIVE TRANSCRIPT
                    </span>
                    <div className="live-wave-bars" aria-hidden="true">
                      <span /><span /><span /><span /><span />
                    </div>
                  </div>
                  <div className="live-stream-scroll">
                    {liveSegments.slice(-3).map((seg, idx) => (
                      <div className="mockup-utterance" key={seg.segment_id || idx}>
                        <div className="speaker-meta">
                          <span className="speaker-num">{seg.speaker_id?.match(/\d+/)?.[0] || '•'}</span>
                          <strong>{seg.speaker_id ? `Speaker ${seg.speaker_id.match(/\d+/)?.[0] || ''}` : 'Live'}</strong>
                        </div>
                        <p className="live-line-text">{seg.text}</p>
                      </div>
                    ))}
                    {liveInterimText && (
                      <p className="live-interim-text">{liveInterimText}</p>
                    )}
                    {!liveSegments.length && !liveInterimText && (
                      <p className="live-waiting-text">Listening for speech…</p>
                    )}
                  </div>
                </div>
              ) : (
                <div className="studio-pulse-card">
                  <div className="pulse-card-head">
                    <span>Workspace Intelligence</span>
                    <button
                      type="button"
                      className="subtle-link-button"
                      onClick={() => setOverlayMode('ask')}
                    >
                      Open AI Chat <ArrowUpRight size={12} />
                    </button>
                  </div>
                  <div className="pulse-metrics-row">
                    <div className="pulse-metric">
                      <strong>{meetingsCount}</strong>
                      <span>Meetings</span>
                    </div>
                    <div className="pulse-metric">
                      <strong>{readyMeetingsCount}</strong>
                      <span>MoMs Ready</span>
                    </div>
                    <div className="pulse-metric">
                      <strong>{memories.length}</strong>
                      <span>Memories</span>
                    </div>
                  </div>
                  <div className="pulse-prompts-list">
                    <button
                      type="button"
                      className="pulse-prompt-chip"
                      onClick={() => void submitQuestion('Summarize the key decisions from my latest meetings.')}
                    >
                      <Sparkles size={13} />
                      <span>Summarize latest decisions</span>
                      <ArrowRight size={12} />
                    </button>
                    <button
                      type="button"
                      className="pulse-prompt-chip"
                      onClick={() => void submitQuestion('List open action items and owners across my meetings.')}
                    >
                      <Clock3 size={13} />
                      <span>List open action items</span>
                      <ArrowRight size={12} />
                    </button>
                    <button
                      type="button"
                      className="pulse-prompt-chip"
                      onClick={() => {
                        if (heroPreviewRecording) {
                          void openTranscript(heroPreviewRecording)
                        } else {
                          setOverlayMode('ask')
                        }
                      }}
                    >
                      <FileText size={13} />
                      <span>{heroPreviewRecording ? `Open "${heroPreviewRecording.title}"` : 'Ask Anything across notes'}</span>
                      <ArrowRight size={12} />
                    </button>
                  </div>
                </div>
              )}
            </section>
          )}

        {selectedRecordingId && activeRecording ? (
          <MeetingDetailView
            key={activeRecording.id}
            recordingId={activeRecording.id}
            title={activeRecording.title}
            date={activeRecording.date}
            duration={activeRecording.durationShort}
            status={activeRecording.status}
            language={transcriptLanguage ?? activeRecording.language ?? null}
            audioUrl={audioUrl}
            fullText={transcriptText}
            segments={transcriptSegments}
            speakerNames={activeRecording.speakerNames}
            notes={activeRecording.notes}
            template={activeRecording.template}
            actionItemsDone={activeRecording.actionItemsDone}
            mom={activeRecording.mom}
            linkedMemories={memories.filter((m) => m.recordingId === activeRecording.id)}
            isConnected={Boolean(accessToken)}
            hasConsent={externalConsent}
            busy={backendBusy}
            onBack={() => setSelectedRecordingId(null)}
            onSaveMetadata={(patch) => saveRecordingMetadata(activeRecording.id, patch)}
            onTranscribe={() => transcribeExistingRecording(activeRecording)}
            onConnectSettings={() => {
              setSelectedRecordingId(null)
              setMainTab('settings')
            }}
            onNotify={setNotice}
            onOpenMemory={(memId) => {
              const found = memories.find((m) => m.id === memId)
              if (found) setEditing(found)
            }}
          />
        ) : (
          <>
            {mainTab === 'meetings' && (
              <section className="meetings-workspace" aria-label="Meetings">
                {overlayMode === 'ask' && (
                  <div className="ask-section">
                    <div className="ask-header-row">
                      <button
                        type="button"
                        className="soft-pill-button compact"
                        onClick={() => setOverlayMode('none')}
                      >
                        <ArrowLeft size={13} /> Meetings
                      </button>
                      <div className="ask-header-actions">
                        <button
                          type="button"
                          className="soft-pill-button compact"
                          onClick={() => setOverlayMode('memories')}
                        >
                          Memories ({memories.length})
                        </button>
                        <button
                          type="button"
                          className="soft-pill-button compact"
                          onClick={() => {
                            setConversationId(null)
                            setMessages(starterMessages)
                          }}
                        >
                          <Plus size={13} /> New chat
                        </button>
                      </div>
                    </div>

                    <div className="ask-mode-bar">
                      <button
                        type="button"
                        className={`ask-mode-pill ${askMode === 'ask' ? 'active' : ''}`}
                        onClick={() => setAskMode('ask')}
                      >
                        <Sparkles size={13} /> Ask AI (RAG)
                      </button>
                      <button
                        type="button"
                        className={`ask-mode-pill ${askMode === 'agent' ? 'active' : ''}`}
                        onClick={() => setAskMode('agent')}
                      >
                        <Wrench size={13} /> Agent (Tools &amp; MCP)
                      </button>
                    </div>

                    <div className="chat-suggestions">
                      <button onClick={() => void submitQuestion('What were the product launch priorities?')}>
                        <Sparkles size={13} /> Launch priorities
                      </button>
                      <button onClick={() => void submitQuestion('What did we decide in the design review?')}>
                        <FileText size={13} /> Design review
                      </button>
                      <button onClick={() => void submitQuestion('What demo was scheduled for Thursday?')}>
                        <Bookmark size={13} /> Demo schedule
                      </button>
                    </div>

                    <div className="chat-thread">
                      {messages.map((message) => (
                        <div className={`chat-message ${message.role}`} key={message.id}>
                          <div className={`chat-avatar ${message.role}`}>
                            {message.role === 'assistant' ? <TrivimLogo size={16} /> : userInitials}
                          </div>
                          <div className="chat-message-body">
                            <div className="chat-message-label">
                              {message.role === 'assistant' ? 'Trivim AI' : 'You'}
                            </div>
                            <p>{message.content}</p>
                            {!!message.toolsUsed?.length && (
                              <div className="agent-tool-pills">
                                {message.toolsUsed.map((tool, index) => (
                                  <span className="agent-tool-pill" key={`${tool.tool}-${index}`}>
                                    <Wrench size={11} /> {tool.tool}
                                    {tool.status ? ` · ${tool.status}` : ''}
                                  </span>
                                ))}
                              </div>
                            )}
                            {!!message.sources?.length && (
                              <div className="source-list">
                                {message.sources.map((source) => (
                                  <button
                                    key={source.id}
                                    className="source-card"
                                    onClick={() => {
                                      setEditing(source)
                                      setOverlayMode('memories')
                                    }}
                                  >
                                    <span className={`source-dot ${source.color}`} />
                                    <span>
                                      <strong>{source.title}</strong>
                                      <small>{source.source}</small>
                                    </span>
                                    <ArrowRight size={13} />
                                  </button>
                                ))}
                              </div>
                            )}
                            {!!message.recordingMatches?.length && (
                              <div className="source-list">
                                {message.recordingMatches.map((match) => (
                                  <button
                                    key={match.id}
                                    className="source-card"
                                    onClick={() => {
                                      const rec = recordings.find((r) => r.id === match.id)
                                      if (rec) void openTranscript(rec)
                                    }}
                                  >
                                    <span className="source-dot" />
                                    <span>
                                      <strong>{match.title}</strong>
                                      <small>{match.snippet}</small>
                                    </span>
                                    <ArrowRight size={13} />
                                  </button>
                                ))}
                              </div>
                            )}
                          </div>
                        </div>
                      ))}
                      <div ref={chatEndRef} />
                    </div>

                    {pendingApproval && (
                      <div className="agent-approval-card">
                        <div className="agent-approval-head">
                          <ShieldCheck size={15} />
                          <strong>Approval required: {pendingApproval.action.tool}</strong>
                        </div>
                        {pendingApproval.action.reason && (
                          <p className="agent-approval-reason">{pendingApproval.action.reason}</p>
                        )}
                        <pre className="agent-approval-args">
                          {JSON.stringify(pendingApproval.action.arguments, null, 2)}
                        </pre>
                        <div className="agent-approval-actions">
                          <button
                            type="button"
                            className="teal-pill-button compact"
                            disabled={backendBusy}
                            onClick={() => void handleAgentDecision('approve')}
                          >
                            <Check size={13} /> Approve &amp; run
                          </button>
                          <button
                            type="button"
                            className="soft-pill-button compact"
                            disabled={backendBusy}
                            onClick={() => void handleAgentDecision('reject')}
                          >
                            <X size={13} /> Reject
                          </button>
                        </div>
                      </div>
                    )}

                    <form
                      className="chat-composer"
                      onSubmit={(event) => {
                        event.preventDefault()
                        void submitQuestion(query)
                      }}
                    >
                      <textarea
                        value={query}
                        onChange={(event) => setQuery(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key === 'Enter' && !event.shiftKey) {
                            event.preventDefault()
                            void submitQuestion(query)
                          }
                        }}
                        placeholder="Ask across your meetings, transcripts, and memories..."
                        rows={2}
                      />
                      <div className="composer-bottom">
                        <span>
                          {accessToken
                            ? askMode === 'agent'
                              ? 'Controlled agent with allowlisted & MCP tools'
                              : 'Hybrid + reranked AI retrieval'
                            : 'Searches notes & meeting transcripts'}
                        </span>
                        <button type="submit" className="teal-pill-button compact" disabled={!query.trim() || backendBusy}>
                          <Send size={13} /> Ask
                        </button>
                      </div>
                    </form>
                  </div>
                )}

                {overlayMode === 'memories' && (
                  <div className="memories-section">
                    <div className="ask-header-row">
                      <button
                        type="button"
                        className="soft-pill-button compact"
                        onClick={() => setOverlayMode('none')}
                      >
                        <ArrowLeft size={13} /> Meetings
                      </button>
                      <button
                        type="button"
                        className="teal-pill-button compact"
                        onClick={() => setShowNewMemory(true)}
                      >
                        <Plus size={14} /> Add memory
                      </button>
                    </div>

                    <div className="library-toolbar">
                      <label className="library-search">
                        <Search size={15} />
                        <input
                          ref={searchInputRef}
                          id="memory-search"
                          value={searchText}
                          onChange={(event) => {
                            setSearchText(event.target.value)
                            if (!event.target.value) setRemoteSearchResults(null)
                          }}
                          placeholder="Search memories..."
                        />
                        <kbd>⌘ K</kbd>
                      </label>
                      <label className="filter-select">
                        <Filter size={14} />
                        <select value={category} onChange={(event) => setCategory(event.target.value)}>
                          <option>All memories</option>
                          <option>Work</option>
                          <option>Personal</option>
                          <option>Ideas</option>
                        </select>
                        <ChevronDown size={13} />
                      </label>
                      <button className="sort-button" onClick={() => setSortNewest((current) => !current)}>
                        <Clock3 size={14} /> {sortNewest ? 'Recent' : 'Oldest'}
                      </button>
                    </div>

                    <div className="dictation-card-stack">
                      {filteredMemories.map((memory) => (
                        <article className="memory-row-card" key={memory.id}>
                          <div className="memory-row-top">
                            <span className={`memory-category ${memory.color}`}>{memory.category}</span>
                            <span className="dictation-duration">{memory.date}</span>
                            <button
                              className="icon-ghost-button"
                              onClick={() => setEditing(memory)}
                              aria-label={`Edit ${memory.title}`}
                            >
                              <MoreHorizontal size={16} />
                            </button>
                          </div>
                          <button className="memory-row-body" onClick={() => setEditing(memory)}>
                            <h3>{memory.title}</h3>
                            <p>{memory.summary}</p>
                          </button>
                          {accessToken && externalConsent && memory.embeddingStatus && memory.embeddingStatus !== 'indexed' && (
                            <button
                              className="memory-reindex-button"
                              disabled={backendBusy}
                              onClick={() => void retryMemoryIndex(memory.id)}
                            >
                              Retry search indexing
                            </button>
                          )}
                          <div className="memory-row-footer">
                            <span>
                              <FileText size={13} /> {memory.source}
                            </span>
                            <button className="icon-ghost-button" onClick={() => setEditing(memory)} aria-label="Open memory">
                              <ArrowRight size={14} />
                            </button>
                          </div>
                        </article>
                      ))}
                      {!filteredMemories.length && (
                        <div className="empty-card">
                          <p>No memories match your filter.</p>
                          <button
                            className="soft-pill-button"
                            onClick={() => {
                              setSearchText('')
                              setCategory('All memories')
                            }}
                          >
                            Clear filters
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </section>
            )}

            {mainTab === 'dictations' && (
              <section className="dictations-feed" aria-label="Dictations">
                <label className="library-search recording-search-bar">
                  <Search size={15} />
                  <input
                    value={recordingQuery}
                    onChange={(event) => setRecordingQuery(event.target.value)}
                    placeholder="Search recordings, dictations, and transcripts..."
                  />
                  {recordingQuery && (
                    <button
                      type="button"
                      className="icon-ghost-button"
                      onClick={() => setRecordingQuery('')}
                      aria-label="Clear search"
                    >
                      <X size={14} />
                    </button>
                  )}
                </label>
                {dictationGroups.map((group) => (
                  <div className="date-group" key={group.label}>
                    <h2 className="date-group-label">{group.label}</h2>
                    <div className="dictation-card-stack">
                      {group.items.map((item) => (
                        <div className="meeting-list-card" key={item.id}>
                          <button
                            type="button"
                            className="meeting-card-main"
                            onClick={() => void openTranscript(item)}
                          >
                            <span className="meeting-icon-box">
                              <Mic size={18} strokeWidth={1.8} />
                            </span>
                            <span className="meeting-card-info">
                              <strong>{item.title}</strong>
                              <span className="meeting-meta-line">
                                {item.timeLabel} · {item.durationShort} ·{' '}
                                <span className="view-transcript-link">
                                  {item.status === 'Ready'
                                    ? 'Open Transcript'
                                    : item.status === 'Processing'
                                      ? 'Processing...'
                                      : accessToken
                                        ? 'Transcribe Audio'
                                        : 'Open Recording'}
                                </span>
                              </span>
                              {item.previewText && (
                                <span className="meeting-preview-snippet">{item.previewText}</span>
                              )}
                            </span>
                          </button>
                          <button
                            type="button"
                            className="meeting-trash-button"
                            onClick={() => void removeRecording(item.id)}
                            aria-label={`Delete ${item.title}`}
                          >
                            <Trash2 size={15} />
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
                {!dictationGroups.length && (
                  <div className="empty-card">
                    <p>No dictations yet. Record a microphone clip or upload an audio file to see it here.</p>
                  </div>
                )}
              </section>
            )}

            {mainTab === 'settings' && (
              <section className="settings-stack" aria-label="Settings">
                <section className="settings-card">
                  <div className="settings-card-heading">
                    <div>
                      <h3>{accessToken ? 'Account' : 'Connect an account'}</h3>
                      <p>{accessToken ? 'Your account is connected to the Trivim backend.' : 'Sign in to sync recordings, Deepgram transcripts, and memories.'}</p>
                    </div>
                    <span className="profile-avatar">{userInitials}</span>
                  </div>
                  {!accessToken ? (
                    <AuthForm
                      email={authEmail}
                      password={authPassword}
                      mode={authMode}
                      busy={authBusy}
                      onEmailChange={setAuthEmail}
                      onPasswordChange={setAuthPassword}
                      onModeChange={() => setAuthMode((mode) => (mode === 'login' ? 'register' : 'login'))}
                      onSubmit={(event) => void submitAuth(event)}
                    />
                  ) : (
                    <>
                      <label className="field-label">
                        Email address
                        <input value={apiUser?.email || ''} readOnly />
                      </label>
                      <div className="settings-data-actions">
                        <span className="privacy-badge">
                          <Check size={13} /> Connected
                        </span>
                        <button className="soft-pill-button" onClick={() => void signOut()}>
                          Sign out
                        </button>
                      </div>
                    </>
                  )}
                </section>

                <section className="settings-card">
                  <div className="settings-card-heading">
                    <div>
                      <h3>Privacy &amp; data</h3>
                      <p>{accessToken ? 'Control external AI processing and account exports.' : 'Demo data is saved in this browser only.'}</p>
                    </div>
                    <span className="privacy-badge">
                      <Check size={13} /> {accessToken ? 'Account storage' : 'On this device'}
                    </span>
                  </div>
                  {accessToken ? (
                    <label className="privacy-row">
                      <span>
                        <strong>External AI processing</strong>
                        <small>Required for Deepgram transcription, speaker separation, and AI answers.</small>
                      </span>
                      <input
                        type="checkbox"
                        checked={externalConsent}
                        onChange={(event) => void updateExternalConsent(event.target.checked)}
                      />
                    </label>
                  ) : (
                    <div className="privacy-row">
                      <span>
                        <strong>Local storage</strong>
                        <small>Saved memories, dictations, recordings, and chat</small>
                      </span>
                      <span className="privacy-on">Enabled</span>
                    </div>
                  )}
                  <div className="settings-data-actions">
                    <button className="soft-pill-button" onClick={() => void exportMemories()} disabled={backendBusy}>
                      <ArrowRight size={13} /> Export data
                    </button>
                    <button className="danger-pill-button" onClick={() => void clearData()} disabled={backendBusy}>
                      <Trash2 size={14} /> {accessToken ? 'Delete account data' : 'Clear local data'}
                    </button>
                  </div>
                </section>

                <section className="settings-card">
                  <div className="settings-card-heading">
                    <div>
                      <h3>Speech recognition &amp; speakers</h3>
                      <p>
                        {asrCapabilities
                          ? asrCapabilities.asr_provider === 'deepgram'
                            ? `Deepgram ${asrCapabilities.asr_model || 'nova-3'} · language=${selectedLanguage}${asrCapabilities.smart_format ? ' · smart formatting' : ''}`
                            : asrCapabilities.asr_provider === 'groq'
                              ? `Groq ${asrCapabilities.asr_model || 'whisper-large-v3-turbo'} · language=${selectedLanguage}`
                              : asrCapabilities.asr_provider === 'openai'
                                ? `OpenAI ${asrCapabilities.asr_model || 'whisper-1'} ASR`
                                : 'Choose an STT provider below and enter your API key to enable cloud transcription.'
                          : 'Choose Deepgram Nova-3, Groq Whisper, or OpenAI Whisper when signed in.'}
                      </p>
                    </div>
                    <span className="provider-status">
                      {asrCapabilities
                        ? asrCapabilities.asr_configured
                          ? asrCapabilities.asr_provider === 'deepgram'
                            ? 'Deepgram Ready'
                            : asrCapabilities.asr_provider === 'groq'
                              ? 'Groq STT Ready'
                              : 'OpenAI STT Ready'
                          : 'Key missing'
                        : 'Local demo'}
                    </span>
                  </div>
                  {(['deepgram', 'groq', 'openai'] as const).map((provider) => {
                    const status = sttProviders.find((item) => item.provider === provider)
                    const providerName =
                      provider === 'deepgram'
                        ? 'Deepgram Nova-3'
                        : provider === 'groq'
                          ? 'Groq Whisper'
                          : 'OpenAI Whisper'
                    const providerDesc =
                      provider === 'deepgram'
                        ? 'Real-time streaming + speaker diarization (nova-3)'
                        : provider === 'groq'
                          ? 'Ultra-fast Whisper v3 Turbo speech-to-text'
                          : 'High-accuracy Whisper & GPT-4o Transcribe'
                    const badgeText = status
                      ? status.selected
                        ? status.user_key_configured
                          ? `Active · Your key ${status.key_hint || ''}`.trim()
                          : status.server_key_configured
                            ? 'Active · Server key'
                            : 'Selected · No key'
                        : status.user_key_configured
                          ? `Your key ${status.key_hint || ''}`.trim()
                          : status.server_key_configured
                            ? 'Server key'
                            : 'No key'
                      : accessToken
                        ? 'Configure'
                        : 'Sign in required'
                    const isEditingThis = sttEditorOpen && selectedSttProvider === provider
                    return (
                      <div className="provider-row" key={provider}>
                        <span className={`provider-logo ${provider}-mark`}>{providerName.slice(0, 1)}</span>
                        <span>
                          <strong>{providerName}</strong>
                          <small>{providerDesc}</small>
                        </span>
                        <span className="provider-row-actions">
                          <span className="provider-status">{badgeText}</span>
                          {accessToken && (
                            <button
                              type="button"
                              className="soft-pill-button"
                              onClick={() => selectSttCard(provider)}
                            >
                              {isEditingThis ? 'Editing' : status?.selected ? 'Edit key' : 'Use / Set key'}
                            </button>
                          )}
                        </span>
                      </div>
                    )
                  })}
                  {accessToken && (
                    <div className="provider-admin">
                      <label className="field-label">
                        Active STT provider
                        <select
                          value={selectedSttProvider}
                          onChange={(event) => selectSttCard(event.target.value as ApiUserSttProvider['provider'])}
                        >
                          <option value="deepgram">Deepgram Nova-3 (deepgram)</option>
                          <option value="groq">Groq Whisper (groq)</option>
                          <option value="openai">OpenAI Whisper (openai)</option>
                        </select>
                      </label>
                      <label className="field-label">
                        Your STT API key for {selectedSttProvider} (stored encrypted on server)
                        <div className="provider-key-row">
                          <input
                            type={showSttApiKey ? 'text' : 'password'}
                            value={sttApiKey}
                            onChange={(event) => setSttApiKey(event.target.value)}
                            placeholder={(() => {
                              const current = sttProviders.find((item) => item.provider === selectedSttProvider)
                              if (current?.user_key_configured) {
                                return `Saved key (${current.key_hint}) — enter a new key to replace`
                              }
                              if (current?.server_key_configured) {
                                return 'Optional — server key configured, or paste your own key'
                              }
                              return `Paste your ${selectedSttProvider} STT API key...`
                            })()}
                            autoComplete="off"
                          />
                          <button
                            type="button"
                            className="soft-pill-button"
                            onClick={() => setShowSttApiKey((visible) => !visible)}
                          >
                            {showSttApiKey ? 'Hide' : 'Show'}
                          </button>
                        </div>
                      </label>
                      <label className="field-label">
                        STT model
                        <input value={selectedSttModel} onChange={(event) => setSelectedSttModel(event.target.value)} />
                      </label>
                      <div className="provider-actions-bar">
                        <button
                          type="button"
                          className="soft-pill-button"
                          disabled={sttBusy}
                          onClick={() => void saveSttSettings()}
                        >
                          {sttBusy ? 'Saving...' : 'Save & Use STT Provider'}
                        </button>
                        {sttProviders.find((item) => item.provider === selectedSttProvider)?.user_key_configured && (
                          <button
                            type="button"
                            className="soft-pill-button"
                            disabled={sttBusy}
                            onClick={() => void removeUserSttKey(selectedSttProvider)}
                          >
                            Remove my key
                          </button>
                        )}
                      </div>
                    </div>
                  )}
                  <label className="privacy-row">
                    <span>
                      <strong>Separate speakers (Speaker 1, Speaker 2)</strong>
                      <small>Runs speaker diarization per recording without guessing real names.</small>
                    </span>
                    <input
                      type="checkbox"
                      checked={diarizeEnabled}
                      onChange={(event) => setDiarizeEnabled(event.target.checked)}
                    />
                  </label>
                  <label className="field-label">
                    Custom boosted vocabulary (names, products, acronyms)
                    <input
                      value={keytermsText}
                      onChange={(event) => setKeytermsText(event.target.value)}
                      placeholder="e.g. Trivim, Deepgram, Rahul, Q3 Launch"
                    />
                  </label>
                </section>

                <section className="settings-card">
                  <div className="settings-card-heading">
                    <div>
                      <h3>AI summary, reranking &amp; chat providers</h3>
                      <p>Choose which AI provider powers your summaries, MoM, search reranking &amp; Agent tools, and optionally enter your own API key.</p>
                    </div>
                    <span className="provider-status">{asrCapabilities?.llm_configured ? 'LLM Ready' : 'Highlights mode'}</span>
                  </div>
                  {(['groq', 'google', 'openai', 'anthropic'] as const).map((provider) => {
                    const status = providerSettings.find((item) => item.provider === provider)
                    const providerName =
                      provider === 'groq'
                        ? 'Groq Cloud'
                        : provider === 'openai'
                          ? 'OpenAI'
                          : provider === 'anthropic'
                            ? 'Anthropic'
                            : 'Google Gemini'
                    const providerDesc =
                      provider === 'groq'
                        ? 'Low-latency GPT-OSS & Qwen models'
                        : provider === 'google'
                          ? 'Free tier available via Google AI Studio'
                          : 'Frontier LLM provider'
                    const badgeText = status
                      ? status.selected
                        ? status.enabled
                          ? status.user_key_configured
                            ? `Active · Your key ${status.key_hint || ''}`.trim()
                            : 'Active · Server key'
                          : 'Paused'
                        : status.user_key_configured
                          ? `Your key ${status.key_hint || ''}`.trim()
                          : status.server_key_configured
                            ? 'Server key'
                            : 'No key'
                      : accessToken
                        ? 'Configure'
                        : 'Sign in required'
                    const isEditingThis = providerEditorOpen && selectedProvider === provider
                    return (
                      <div className="provider-row" key={provider}>
                        <span className={`provider-logo ${provider}-mark`}>{providerName.slice(0, 1)}</span>
                        <span>
                          <strong>{providerName}</strong>
                          <small>{providerDesc}</small>
                        </span>
                        <span className="provider-row-actions">
                          <span className="provider-status">{badgeText}</span>
                          {accessToken && (
                            <button
                              type="button"
                              className="soft-pill-button"
                              onClick={() => selectProviderCard(provider)}
                            >
                              {isEditingThis ? 'Editing' : status?.selected ? 'Edit key' : 'Use / Set key'}
                            </button>
                          )}
                        </span>
                      </div>
                    )
                  })}
                  {accessToken ? (
                    <div className="provider-admin">
                      <label className="field-label">
                        Active provider
                        <select
                          value={selectedProvider}
                          onChange={(event) => selectProviderCard(event.target.value as ApiUserProvider['provider'])}
                        >
                          <option value="groq">Groq Cloud (groq)</option>
                          <option value="google">Google Gemini (google)</option>
                          <option value="openai">OpenAI (openai)</option>
                          <option value="anthropic">Anthropic (anthropic)</option>
                        </select>
                      </label>
                      <label className="field-label">
                        Your API key for {selectedProvider} (stored encrypted on server)
                        <div className="provider-key-row">
                          <input
                            type={showProviderApiKey ? 'text' : 'password'}
                            value={providerApiKey}
                            onChange={(event) => setProviderApiKey(event.target.value)}
                            placeholder={(() => {
                              const current = providerSettings.find((item) => item.provider === selectedProvider)
                              if (current?.user_key_configured) {
                                return `Saved key (${current.key_hint}) — enter a new key to replace`
                              }
                              if (current?.server_key_configured) {
                                return 'Optional — server key configured, or paste your own key'
                              }
                              return `Paste your ${selectedProvider} API key...`
                            })()}
                            autoComplete="off"
                          />
                          <button
                            type="button"
                            className="soft-pill-button"
                            onClick={() => setShowProviderApiKey((visible) => !visible)}
                          >
                            {showProviderApiKey ? 'Hide' : 'Show'}
                          </button>
                        </div>
                      </label>
                      <label className="field-label">
                        Model
                        <input value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)} />
                      </label>
                      <label className="privacy-row">
                        <span>
                          <strong>Provider enabled</strong>
                          <small>Disable to pause new AI jobs for your account.</small>
                        </span>
                        <input
                          type="checkbox"
                          checked={providerEnabled}
                          onChange={(event) => setProviderEnabled(event.target.checked)}
                        />
                      </label>
                      <div className="provider-actions-bar">
                        <button
                          type="button"
                          className="soft-pill-button"
                          disabled={providerBusy}
                          onClick={() => void saveProviderSettings()}
                        >
                          {providerBusy ? 'Saving...' : 'Save & Use Provider'}
                        </button>
                        {providerSettings.find((item) => item.provider === selectedProvider)?.user_key_configured && (
                          <button
                            type="button"
                            className="soft-pill-button"
                            disabled={providerBusy}
                            onClick={() => void removeUserProviderKey(selectedProvider)}
                          >
                            Remove my key
                          </button>
                        )}
                      </div>
                    </div>
                  ) : (
                    <p className="field-label">Sign in to choose your AI provider or enter your own API key.</p>
                  )}
                </section>

                {accessToken && (
                  <section className="settings-card">
                    <div className="settings-card-heading">
                      <div>
                        <h3>Usage, security &amp; tools</h3>
                        <p>
                          {usageSummary
                            ? `${usageSummary.total_calls} total calls · ${usageSummary.total_tokens.toLocaleString()} tokens · ${Math.round(usageSummary.total_audio_seconds)}s audio · ~$${usageSummary.total_estimated_cost_usd.toFixed(4)} (${usageSummary.window_days}d)`
                            : 'Metering active for STT, LLM, and embeddings.'}
                        </p>
                      </div>
                      <span className="provider-status">{agentToolCount} tools active</span>
                    </div>

                    {(() => {
                      const byOp = usageSummary?.by_operation ?? []
                      const byProv = usageSummary?.by_provider ?? []
                      const sttOp = byOp.find((op) => op.operation === 'transcription')
                      const sttCalls = sttOp?.calls ?? byProv.find((p) => p.provider === 'deepgram')?.calls ?? 0
                      const sttCost = sttOp?.estimated_cost_usd ?? byProv.find((p) => p.provider === 'deepgram')?.estimated_cost_usd ?? 0
                      const audioSec = Math.round(usageSummary?.total_audio_seconds ?? 0)
                      const llmCalls = Math.max(0, (usageSummary?.total_calls ?? 0) - sttCalls)
                      const llmCost = Math.max(0, (usageSummary?.total_estimated_cost_usd ?? 0) - sttCost)
                      const activeLlm = providerSettings.find((item) => item.selected)
                      const sttLabel = asrCapabilities?.asr_configured
                        ? asrCapabilities.asr_provider === 'groq'
                          ? 'Groq Whisper'
                          : asrCapabilities.asr_provider === 'openai'
                            ? 'OpenAI Whisper'
                            : 'Deepgram Nova-3'
                        : 'Not configured'
                      const llmLabel = activeLlm
                        ? `${activeLlm.provider.toUpperCase()} · ${activeLlm.selected_model || activeLlm.default_model}`
                        : `${selectedProvider.toUpperCase()} · ${selectedModel}`
                      const totalCalls = Math.max(1, usageSummary?.total_calls ?? 0)
                      const trackerCards = [
                        {
                          key: 'stt',
                          title: 'Speech-to-Text (STT) Tracker',
                          badge: sttLabel,
                          ready: Boolean(asrCapabilities?.asr_configured),
                          pct: Math.min(100, Math.round((sttCalls / totalCalls) * 100)),
                          meterLabel: `${Math.round((sttCalls / totalCalls) * 100)}% of calls · ${Math.round(audioSec / 60)}m audio`,
                          metrics: [
                            { label: 'Audio Time', value: `${audioSec}s` },
                            { label: 'STT Calls', value: String(sttCalls) },
                            { label: 'Est. Cost', value: `$${sttCost.toFixed(4)}` },
                          ],
                          providers: byProv.filter((p) => p.provider === 'deepgram'),
                        },
                        {
                          key: 'llm',
                          title: 'AI Provider (LLM) Tracker',
                          badge: llmLabel,
                          ready: Boolean(activeLlm?.configured),
                          pct: Math.min(100, Math.round((llmCalls / totalCalls) * 100)),
                          meterLabel: `${Math.round((llmCalls / totalCalls) * 100)}% of calls · ${(usageSummary?.total_tokens ?? 0).toLocaleString()} tokens`,
                          metrics: [
                            { label: 'Tokens', value: (usageSummary?.total_tokens ?? 0).toLocaleString() },
                            { label: 'AI Calls', value: String(llmCalls) },
                            { label: 'Est. Cost', value: `$${llmCost.toFixed(4)}` },
                          ],
                          providers: byProv.filter((p) => p.provider !== 'deepgram'),
                        },
                      ]
                      return (
                        <div className="usage-tracker-grid">
                          {trackerCards.map((card) => (
                            <div className={`usage-tracker-card usage-${card.key}`} key={card.key}>
                              <div className="usage-tracker-head">
                                <strong>{card.title}</strong>
                                <span className={`usage-badge ${card.ready ? 'ready' : ''}`}>{card.badge}</span>
                              </div>
                              <div className="usage-metrics-grid">
                                {card.metrics.map((metric) => (
                                  <div className="usage-metric-box" key={metric.label}>
                                    <span>{metric.label}</span>
                                    <strong>{metric.value}</strong>
                                  </div>
                                ))}
                              </div>
                              <div className="usage-meter-wrap">
                                <div className="usage-meter-bar">
                                  <span style={{ width: `${Math.max(card.pct, card.metrics[1].value !== '0' ? 8 : 0)}%` }} />
                                </div>
                                <small>{card.meterLabel}</small>
                              </div>
                              {card.providers.length > 0 && (
                                <div className="usage-provider-chips">
                                  {card.providers.map((prov) => (
                                    <span className="usage-provider-chip" key={prov.provider}>
                                      {prov.provider}: {prov.calls}× · ${prov.estimated_cost_usd.toFixed(4)}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      )
                    })()}
                  </section>
                )}
              </section>
            )}
          </>
        )}
        </main>
      </div>

      {notice && <Toast message={notice} onDismiss={() => setNotice('')} />}

      {showImportNote && accessToken && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget && !importBusy) {
              setShowImportNote(false)
            }
          }}
        >
          <section className="edit-modal" role="dialog" aria-modal="true" aria-labelledby="import-note-title">
            <div className="modal-header">
              <div>
                <p className="eyebrow">NON-AUDIO SOURCE INGESTION</p>
                <h2 id="import-note-title">Import note or document</h2>
              </div>
              <button
                className="icon-ghost-button"
                onClick={() => !importBusy && setShowImportNote(false)}
                aria-label="Close"
              >
                <X size={18} />
              </button>
            </div>
            <label className="field-label">
              Title
              <input
                value={importTitle}
                onChange={(event) => setImportTitle(event.target.value)}
                placeholder="Meeting notes, spec, or document title"
              />
            </label>
            <label className="field-label">
              Upload text/markdown file (.txt, .md, .csv, .json)
              <input
                type="file"
                accept=".txt,.md,.markdown,.csv,.json"
                onChange={(event) => setImportFile(event.target.files?.[0] ?? null)}
              />
            </label>
            {!importFile && (
              <label className="field-label">
                Or paste note content
                <textarea
                  rows={5}
                  value={importContent}
                  onChange={(event) => setImportContent(event.target.value)}
                  placeholder="Paste meeting notes, action items, or reference text..."
                />
              </label>
            )}
            <div className="modal-footer">
              <span className="local-hint">
                {externalConsent ? 'AI extraction + neural indexing' : 'Direct neural indexing (no external AI)'}
              </span>
              <div className="modal-footer-actions">
                <button
                  className="soft-pill-button"
                  disabled={importBusy}
                  onClick={() => setShowImportNote(false)}
                >
                  Cancel
                </button>
                <button
                  className="teal-pill-button"
                  disabled={importBusy || (!importFile && (!importTitle.trim() || !importContent.trim()))}
                  onClick={() => {
                    void (async () => {
                      if (!accessToken) return
                      setImportBusy(true)
                      try {
                        const result = importFile
                          ? await uploadDocumentSource(accessToken, importFile, {
                              title: importTitle.trim() || undefined,
                              extract_memories: externalConsent,
                            })
                          : await ingestTextSource(accessToken, {
                              title: importTitle.trim(),
                              content: importContent.trim(),
                              source_type: 'note',
                              extract_memories: externalConsent,
                            })
                        if (result.job_id) {
                          await waitForJob(result.job_id, accessToken)
                        }
                        const [memPage, recPage, usage] = await Promise.all([
                          listMemories(accessToken),
                          listRecordings(accessToken),
                          getMyUsage(accessToken).catch(() => null),
                        ])
                        setMemories(memPage.items.map(mapApiMemory))
                        setRecordings(recPage.items.map(mapApiRecording))
                        if (usage) setUsageSummary(usage)
                        setImportTitle('')
                        setImportContent('')
                        setImportFile(null)
                        setShowImportNote(false)
                        setNotice('Note imported and indexed.')
                      } catch (error) {
                        setNotice(error instanceof Error ? error.message : 'Failed to import note.')
                      } finally {
                        setImportBusy(false)
                      }
                    })()
                  }}
                >
                  <Check size={14} /> {importBusy ? 'Importing...' : 'Import & Index'}
                </button>
              </div>
            </div>
          </section>
        </div>
      )}

      {(editing || showNewMemory) && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) {
              setEditing(null)
              setShowNewMemory(false)
            }
          }}
        >
          <section className="edit-modal" role="dialog" aria-modal="true" aria-labelledby="modal-title">
            <div className="modal-header">
              <div>
                <p className="eyebrow">{editing ? 'MEMORY DETAILS' : 'ADD TO YOUR MEMORY'}</p>
                <h2 id="modal-title">{editing ? 'Edit memory' : 'New memory'}</h2>
              </div>
              <button
                className="icon-ghost-button"
                onClick={() => {
                  setEditing(null)
                  setShowNewMemory(false)
                }}
                aria-label="Close"
              >
                <X size={18} />
              </button>
            </div>
            <label className="field-label">
              Title
              <input
                value={editing?.title ?? newTitle}
                onChange={(event) =>
                  editing ? setEditing({ ...editing, title: event.target.value }) : setNewTitle(event.target.value)
                }
                placeholder="Give this memory a name"
              />
            </label>
            <label className="field-label">
              What do you want to remember?
              <textarea
                rows={5}
                value={editing?.content ?? newContent}
                onChange={(event) =>
                  editing
                    ? setEditing({ ...editing, content: event.target.value, summary: event.target.value.slice(0, 120) })
                    : setNewContent(event.target.value)
                }
                placeholder="Add a detail, thought, or reminder..."
              />
            </label>
            <div className="modal-footer">
              {editing ? (
                <button className="danger-pill-button" onClick={() => removeMemory(editing.id)}>
                  <Trash2 size={14} /> Delete
                </button>
              ) : (
                <span className="local-hint">
                  <Bookmark size={13} /> Saved on this device
                </span>
              )}
              <div className="modal-footer-actions">
                <button
                  className="soft-pill-button"
                  onClick={() => {
                    setEditing(null)
                    setShowNewMemory(false)
                  }}
                >
                  Cancel
                </button>
                <button
                  className="teal-pill-button"
                  onClick={editing ? saveEdit : saveMemory}
                  disabled={editing ? !editing.title.trim() || !editing.content.trim() : !newTitle.trim() || !newContent.trim()}
                >
                  <Check size={14} /> Save memory
                </button>
              </div>
            </div>
          </section>
        </div>
      )}
    </div>
  )
}

export default App
