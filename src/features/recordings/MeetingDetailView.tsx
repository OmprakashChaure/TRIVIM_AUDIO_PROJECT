import { useMemo, useRef, useState } from 'react'
import {
  ArrowLeft,
  Check,
  Clock3,
  Copy,
  Download,
  Edit3,
  FileAudio,
  Mail,
  MessageSquare,
  Play,
  Search,
  Sparkles,
  Users,
  X,
} from 'lucide-react'
import type { ApiMeetingMom, ApiTranscriptSegment, MeetingTemplate } from '../../types/api'
import {
  TEMPLATE_LABELS,
  buildMeetingMom,
  buildMeetingRecap,
  formatFollowUpEmail,
  formatMarkdownExport,
  formatMomMarkdown,
  formatSlackRecap,
  formatTimestamp,
  resolveSpeakerLabel,
} from './recap'

export type MeetingDetailTab = 'summary' | 'transcript' | 'notes' | 'mom'

type MeetingDetailViewProps = {
  recordingId: string
  title: string
  date: string
  duration: string
  status: string
  language: string | null
  audioUrl: string
  fullText: string
  segments: ApiTranscriptSegment[]
  speakerNames: Record<string, string>
  notes: string
  template: MeetingTemplate
  actionItemsDone: Record<string, boolean>
  mom?: ApiMeetingMom | null
  linkedMemories: Array<{
    id: string
    title: string
    summary: string
    decisions?: string[]
    action_items?: string[]
    topics?: string[]
  }>
  isConnected: boolean
  hasConsent: boolean
  busy: boolean
  onBack: () => void
  onSaveMetadata: (patch: {
    title?: string
    speaker_names?: Record<string, string>
    notes?: string
    template?: MeetingTemplate
    action_items_done?: Record<string, boolean>
  }) => Promise<void>
  onTranscribe: () => Promise<void>
  onConnectSettings: () => void
  onNotify: (message: string) => void
  onOpenMemory: (memoryId: string) => void
}

const SPEAKER_COLORS = ['sp-blue', 'sp-orange', 'sp-emerald', 'sp-violet', 'sp-amber']

function speakerColorClass(speakerId: string | null): string {
  if (!speakerId) return 'sp-muted'
  const match = speakerId.match(/\d+/)
  const index = match ? Math.max(0, Number(match[0]) - 1) : 0
  return SPEAKER_COLORS[index % SPEAKER_COLORS.length]
}

export function MeetingDetailView({
  title,
  date,
  duration,
  status,
  language,
  audioUrl,
  fullText,
  segments,
  speakerNames,
  notes,
  template,
  actionItemsDone,
  mom,
  linkedMemories,
  isConnected,
  hasConsent,
  busy,
  onBack,
  onSaveMetadata,
  onTranscribe,
  onConnectSettings,
  onNotify,
  onOpenMemory,
}: MeetingDetailViewProps) {
  const [activeTab, setActiveTab] = useState<MeetingDetailTab>(segments.length || fullText ? 'summary' : 'transcript')
  const [editingTitle, setEditingTitle] = useState(false)
  const [draftTitle, setDraftTitle] = useState(title)
  const [draftNotes, setDraftNotes] = useState(notes)
  const [transcriptQuery, setTranscriptQuery] = useState('')
  const [renamingSpeaker, setRenamingSpeaker] = useState<string | null>(null)
  const [speakerDraft, setSpeakerDraft] = useState('')
  const [shareChannel, setShareChannel] = useState<'email' | 'slack' | null>(null)
  const [emailTo, setEmailTo] = useState('')
  const [emailSubject, setEmailSubject] = useState('')
  const [emailBody, setEmailBody] = useState('')
  const [slackBody, setSlackBody] = useState('')
  const [slackWebhook, setSlackWebhook] = useState(() => {
    try {
      return localStorage.getItem('trivim-slack-webhook') || ''
    } catch {
      return ''
    }
  })
  const [slackSending, setSlackSending] = useState(false)
  const audioRef = useRef<HTMLAudioElement>(null)

  const recap = useMemo(
    () =>
      buildMeetingRecap({
        fullText,
        segments,
        speakerNames,
        template,
        linkedMemories,
      }),
    [fullText, segments, speakerNames, template, linkedMemories],
  )

  const activeMom = useMemo(
    () =>
      buildMeetingMom({
        title,
        date,
        recap,
        savedMom: mom,
        linkedMemories,
      }),
    [title, date, recap, mom, linkedMemories],
  )

  const uniqueSpeakers = useMemo(() => {
    const keys: string[] = []
    for (const seg of segments) {
      if (seg.speaker_id && !keys.includes(seg.speaker_id)) {
        keys.push(seg.speaker_id)
      }
    }
    return keys
  }, [segments])

  const filteredSegments = useMemo(() => {
    const q = transcriptQuery.trim().toLowerCase()
    if (!q) return segments
    return segments.filter((seg) => {
      const speakerLabel = resolveSpeakerLabel(seg.speaker_id, speakerNames).toLowerCase()
      return seg.text.toLowerCase().includes(q) || speakerLabel.includes(q)
    })
  }, [segments, transcriptQuery, speakerNames])

  const seekAudioTo = (seconds: number) => {
    const audio = audioRef.current
    if (!audio) return
    audio.currentTime = Math.max(0, seconds)
    void audio.play().catch(() => undefined)
  }

  const copyText = async (content: string, label: string) => {
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(content)
        onNotify(`${label} copied to clipboard.`)
        return
      }
    } catch {
      // Fallback below when Clipboard API is restricted
    }
    try {
      const area = document.createElement('textarea')
      area.value = content
      area.setAttribute('readonly', '')
      area.style.position = 'fixed'
      area.style.opacity = '0'
      document.body.appendChild(area)
      area.select()
      const ok = document.execCommand('copy')
      document.body.removeChild(area)
      onNotify(ok ? `${label} copied to clipboard.` : `Could not copy ${label.toLowerCase()}.`)
    } catch {
      onNotify(`Could not copy ${label.toLowerCase()}.`)
    }
  }

  const openEmailDialog = () => {
    const formatted = formatFollowUpEmail({ title, date, recap, mom: activeMom, notes: draftNotes })
    const lines = formatted.split('\n')
    const defaultSubject = lines[0]?.startsWith('Subject:')
      ? lines[0].replace(/^Subject:\s*/i, '').trim()
      : `Follow-up & Notes: ${title} (${date})`
    const bodyWithoutSubject = lines[0]?.startsWith('Subject:') ? lines.slice(2).join('\n') : formatted
    setEmailSubject(defaultSubject)
    setEmailBody(bodyWithoutSubject)
    setShareChannel('email')
  }

  const openSlackDialog = () => {
    setSlackBody(formatSlackRecap({ title, date, recap }))
    setShareChannel('slack')
  }

  const launchMailClient = () => {
    const trimmedBody = emailBody.length > 1800 ? `${emailBody.slice(0, 1800)}\n\n...` : emailBody
    const params = new URLSearchParams({
      view: 'cm',
      fs: '1',
      su: emailSubject.trim(),
      body: trimmedBody,
    })
    if (emailTo.trim()) {
      params.set('to', emailTo.trim())
    }
    const gmailUrl = `https://mail.google.com/mail/?${params.toString()}`
    const opened = window.open(gmailUrl, '_blank', 'noopener,noreferrer')
    if (!opened) {
      const link = document.createElement('a')
      link.href = gmailUrl
      link.target = '_blank'
      link.rel = 'noopener noreferrer'
      link.click()
    }
    void copyText(`Subject: ${emailSubject}\n\n${emailBody}`, 'Follow-up email')
  }

  const downloadEmailDraft = () => {
    const eml = [
      ...(emailTo.trim() ? [`To: ${emailTo.trim()}`] : []),
      `Subject: ${emailSubject.trim() || `Follow-up: ${title}`}`,
      'MIME-Version: 1.0',
      'Content-Type: text/plain; charset=UTF-8',
      '',
      emailBody,
    ].join('\r\n')
    const url = URL.createObjectURL(new Blob([eml], { type: 'message/rfc822' }))
    const link = document.createElement('a')
    link.href = url
    link.download = `${title.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'meeting'}-followup.eml`
    link.click()
    URL.revokeObjectURL(url)
    onNotify('Email draft (.eml) downloaded.')
  }

  const sendToSlackWebhook = async () => {
    const webhook = slackWebhook.trim()
    if (!webhook) {
      await copyText(slackBody, 'Slack recap')
      return
    }
    if (!/^https:\/\/hooks\.slack\.com\/services\//i.test(webhook)) {
      onNotify('Enter a valid Slack Incoming Webhook URL (https://hooks.slack.com/services/...).')
      return
    }
    setSlackSending(true)
    try {
      try {
        localStorage.setItem('trivim-slack-webhook', webhook)
      } catch {
        // ignore storage errors
      }
      await fetch(webhook, {
        method: 'POST',
        mode: 'no-cors',
        headers: { 'Content-Type': 'text/plain;charset=UTF-8' },
        body: JSON.stringify({ text: slackBody }),
      })
      onNotify('Recap sent to Slack channel!')
      setShareChannel(null)
    } catch (error) {
      onNotify(error instanceof Error ? `Slack send failed: ${error.message}` : 'Slack send failed.')
    } finally {
      setSlackSending(false)
    }
  }

  const downloadMarkdown = () => {
    const md = formatMarkdownExport({
      title,
      date,
      duration,
      language,
      recap,
      notes: draftNotes,
      segments,
      fullText,
      speakerNames,
    })
    const url = URL.createObjectURL(new Blob([md], { type: 'text/markdown' }))
    const link = document.createElement('a')
    link.href = url
    link.download = `${title.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'meeting-notes'}.md`
    link.click()
    URL.revokeObjectURL(url)
    onNotify('Markdown meeting notes downloaded.')
  }

  const commitTitle = () => {
    setEditingTitle(false)
    const trimmed = draftTitle.trim()
    if (trimmed && trimmed !== title) {
      void onSaveMetadata({ title: trimmed })
    } else {
      setDraftTitle(title)
    }
  }

  const commitSpeakerRename = (speakerKey: string) => {
    const trimmed = speakerDraft.trim()
    const updated = { ...speakerNames }
    if (trimmed) {
      updated[speakerKey] = trimmed
    } else {
      delete updated[speakerKey]
    }
    setRenamingSpeaker(null)
    void onSaveMetadata({ speaker_names: updated })
  }

  const hasTranscript = status === 'Ready' || segments.length > 0 || Boolean(fullText.trim())

  return (
    <section className="meeting-detail-shell" aria-label="Meeting details">
      <div className="detail-top-bar">
        <button type="button" className="soft-pill-button compact" onClick={onBack}>
          <ArrowLeft size={14} /> All Meetings
        </button>

        <div className="detail-export-actions">
          {isConnected ? (
            <button
              type="button"
              className="soft-pill-button compact"
              disabled={busy}
              onClick={() => void onTranscribe()}
            >
              <Sparkles size={13} />
              {busy ? 'Transcribing…' : hasTranscript ? 'Re-transcribe' : hasConsent ? 'Transcribe with Deepgram' : 'Enable consent & transcribe'}
            </button>
          ) : (
            !hasTranscript && (
              <button type="button" className="teal-pill-button compact" onClick={onConnectSettings}>
                Connect Deepgram
              </button>
            )
          )}
          <button
            type="button"
            className="soft-pill-button compact"
            disabled={!hasTranscript}
            onClick={openEmailDialog}
          >
            <Mail size={13} /> Email
          </button>
          <button
            type="button"
            className="soft-pill-button compact"
            disabled={!hasTranscript}
            onClick={openSlackDialog}
          >
            <MessageSquare size={13} /> Slack
          </button>
          <button type="button" className="soft-pill-button compact" onClick={downloadMarkdown}>
            <Download size={13} /> .md
          </button>
        </div>
      </div>

      <div className="detail-header-card">
        <div className="detail-title-row">
          {editingTitle ? (
            <div className="detail-title-edit">
              <input
                value={draftTitle}
                onChange={(event) => setDraftTitle(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter') commitTitle()
                  if (event.key === 'Escape') {
                    setDraftTitle(title)
                    setEditingTitle(false)
                  }
                }}
                autoFocus
              />
              <button type="button" className="teal-pill-button compact" onClick={commitTitle}>
                <Check size={13} /> Save
              </button>
            </div>
          ) : (
            <button type="button" className="detail-title-trigger" onClick={() => setEditingTitle(true)}>
              <h1>{title}</h1>
              <Edit3 size={14} />
            </button>
          )}
        </div>

        <div className="transcript-meta">
          <span>{date}</span>
          <span>
            <Clock3 size={13} /> {duration}
          </span>
          <span>
            <FileAudio size={13} /> {status}
          </span>
          {language && <span className="language-pill">{language.toUpperCase()}</span>}
          <span className="asr-engine-pill">Deepgram Nova-3</span>
        </div>

        {audioUrl && (
          <audio ref={audioRef} className="recording-player detail-audio-player" controls src={audioUrl}>
            Audio playback is not supported by this browser.
          </audio>
        )}

        <div className="detail-tabs-bar" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'summary'}
            className={activeTab === 'summary' ? 'active' : ''}
            onClick={() => setActiveTab('summary')}
          >
            Summary
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'transcript'}
            className={activeTab === 'transcript' ? 'active' : ''}
            onClick={() => setActiveTab('transcript')}
          >
            Transcript {segments.length > 0 ? `(${segments.length})` : ''}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'notes'}
            className={activeTab === 'notes' ? 'active' : ''}
            onClick={() => setActiveTab('notes')}
          >
            Notes &amp; Memories
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'mom'}
            className={activeTab === 'mom' ? 'active' : ''}
            onClick={() => setActiveTab('mom')}
          >
            MoM
          </button>
        </div>
      </div>

      {activeTab === 'summary' && (
        <div className="detail-tab-panel">
          <div className="detail-section-card">
            <div className="detail-section-head">
              <h3>
                <Sparkles size={15} /> {TEMPLATE_LABELS[template]}
              </h3>
              <select
                className="template-select"
                value={template}
                onChange={(event) => void onSaveMetadata({ template: event.target.value as MeetingTemplate })}
                aria-label="Meeting summary template"
              >
                {Object.entries(TEMPLATE_LABELS).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </div>
            <p className="recap-summary-text">{recap.summary}</p>
            {!recap.isAiGenerated && hasTranscript && (
              <p className="recap-hint">
                Showing instant transcript highlights. Add a free Google Gemini key in backend/.env for AI-synthesized summaries.
              </p>
            )}
          </div>

          {recap.decisions.length > 0 && (
            <div className="detail-section-card">
              <h3>Key Decisions</h3>
              <ul className="recap-list">
                {recap.decisions.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="detail-section-card">
            <div className="detail-section-head">
              <h3>Action Items</h3>
              <button
                type="button"
                className="subtle-link-button"
                onClick={() => void copyText(recap.actionItems.map((a) => `- [ ] ${a}`).join('\n') || 'No action items yet.', 'Action items')}
              >
                <Copy size={12} /> Copy list
              </button>
            </div>
            {recap.actionItems.length > 0 ? (
              <div className="action-checklist">
                {recap.actionItems.map((item, idx) => {
                  const key = `${idx}:${item.slice(0, 40)}`
                  const checked = Boolean(actionItemsDone[key])
                  return (
                    <label className={`action-check-row ${checked ? 'done' : ''}`} key={key}>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={(event) =>
                          void onSaveMetadata({
                            action_items_done: { ...actionItemsDone, [key]: event.target.checked },
                          })
                        }
                      />
                      <span>{item}</span>
                    </label>
                  )
                })}
              </div>
            ) : (
              <p className="muted-empty-text">No explicit action items detected yet.</p>
            )}
          </div>

          {recap.speakerStats.length > 0 && (
            <div className="detail-section-card">
              <h3>
                <Users size={15} /> Speaker Participation
              </h3>
              <div className="speaker-stats-grid">
                {recap.speakerStats.map((stat) => (
                  <div className="speaker-stat-row" key={stat.speakerKey}>
                    <div className="speaker-stat-labels">
                      <strong>{stat.label}</strong>
                      <span>
                        {stat.turns} turns · {stat.sharePercent}%
                      </span>
                    </div>
                    <div className="speaker-stat-bar">
                      <span style={{ width: `${Math.max(4, stat.sharePercent)}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {activeTab === 'transcript' && (
        <div className="detail-tab-panel">
          <div className="detail-section-card">
            <div className="transcript-toolbar">
              <label className="library-search">
                <Search size={14} />
                <input
                  value={transcriptQuery}
                  onChange={(event) => setTranscriptQuery(event.target.value)}
                  placeholder="Find a word or speaker in this transcript..."
                />
                {transcriptQuery && (
                  <button
                    type="button"
                    className="icon-ghost-button"
                    onClick={() => setTranscriptQuery('')}
                    aria-label="Clear search"
                  >
                    <X size={13} />
                  </button>
                )}
              </label>
              <button
                type="button"
                className="soft-pill-button compact"
                disabled={!hasTranscript}
                onClick={() =>
                  void copyText(
                    segments.length
                      ? segments
                          .map((s) => `[${formatTimestamp(s.start_time)}] ${resolveSpeakerLabel(s.speaker_id, speakerNames)}: ${s.text}`)
                          .join('\n')
                      : fullText,
                    'Transcript',
                  )
                }
              >
                <Copy size={13} /> Copy all
              </button>
            </div>

            {uniqueSpeakers.length > 0 && (
              <div className="speaker-rename-bar">
                <span className="rename-hint">Click a speaker to rename:</span>
                {uniqueSpeakers.map((key) =>
                  renamingSpeaker === key ? (
                    <span className="speaker-rename-inline" key={key}>
                      <input
                        value={speakerDraft}
                        onChange={(event) => setSpeakerDraft(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key === 'Enter') commitSpeakerRename(key)
                          if (event.key === 'Escape') setRenamingSpeaker(null)
                        }}
                        placeholder="Enter name..."
                        autoFocus
                      />
                      <button type="button" className="teal-pill-button compact" onClick={() => commitSpeakerRename(key)}>
                        Save
                      </button>
                    </span>
                  ) : (
                    <button
                      type="button"
                      key={key}
                      className={`speaker-chip ${speakerColorClass(key)}`}
                      onClick={() => {
                        setRenamingSpeaker(key)
                        setSpeakerDraft(speakerNames[key] || '')
                      }}
                    >
                      {resolveSpeakerLabel(key, speakerNames)} <Edit3 size={11} />
                    </button>
                  ),
                )}
              </div>
            )}

            {filteredSegments.length > 0 ? (
              <div className="detail-transcript-bubbles">
                {filteredSegments.map((seg, idx) => {
                  const label = resolveSpeakerLabel(seg.speaker_id, speakerNames)
                  const numMatch = seg.speaker_id?.match(/\d+/)?.[0]
                  const badge = speakerNames[seg.speaker_id || '']
                    ? speakerNames[seg.speaker_id || ''].slice(0, 2).toUpperCase()
                    : numMatch || '?'
                  return (
                    <div className="speaker-bubble-row" key={seg.segment_id || idx}>
                      <span className={`speaker-avatar-dot ${speakerColorClass(seg.speaker_id)}`}>{badge}</span>
                      <div className="speaker-bubble-body">
                        <div className="speaker-bubble-head">
                          <strong>{label}</strong>
                          <button
                            type="button"
                            className="timestamp-jump-pill"
                            onClick={() => seekAudioTo(seg.start_time)}
                            title={audioUrl ? 'Play from this timestamp' : 'Timestamp'}
                          >
                            {audioUrl && <Play size={10} fill="currentColor" />}
                            {formatTimestamp(seg.start_time)}
                          </button>
                        </div>
                        <p>{seg.text}</p>
                      </div>
                    </div>
                  )
                })}
              </div>
            ) : fullText ? (
              <div className="transcript-body">
                <span className="transcript-time">00:00</span>
                <p>{fullText}</p>
              </div>
            ) : (
              <div className="empty-card">
                <p>
                  {isConnected
                    ? 'No transcript yet. Click "Transcribe with Deepgram" above to run Nova-3 speech recognition.'
                    : 'No transcript saved locally yet. Connect Deepgram in Settings to transcribe uploaded audio.'}
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'notes' && (
        <div className="detail-tab-panel">
          <div className="detail-section-card">
            <div className="detail-section-head">
              <h3>Personal Notes</h3>
              <button
                type="button"
                className="teal-pill-button compact"
                onClick={() => void onSaveMetadata({ notes: draftNotes }).then(() => onNotify('Notes saved.'))}
              >
                <Check size={13} /> Save notes
              </button>
            </div>
            <textarea
              className="detail-notes-editor"
              rows={7}
              value={draftNotes}
              onChange={(event) => setDraftNotes(event.target.value)}
              placeholder="Write your takeaways, follow-ups, or observations from this meeting..."
            />
          </div>

          {linkedMemories.length > 0 && (
            <div className="detail-section-card">
              <h3>Extracted Memories ({linkedMemories.length})</h3>
              <div className="source-list">
                {linkedMemories.map((mem) => (
                  <button type="button" className="source-card" key={mem.id} onClick={() => onOpenMemory(mem.id)}>
                    <span className="source-dot" />
                    <span>
                      <strong>{mem.title}</strong>
                      <small>{mem.summary}</small>
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {activeTab === 'mom' && (
        <div className="detail-tab-panel">
          <div className="detail-section-card">
            <div className="detail-section-head">
              <h3>
                <Sparkles size={15} /> Minutes of Meeting (MoM)
              </h3>
              <div className="detail-export-actions">
                <button
                  type="button"
                  className="soft-pill-button compact"
                  disabled={!hasTranscript}
                  onClick={() => void copyText(formatMomMarkdown(activeMom), 'Minutes of Meeting')}
                >
                  <Copy size={13} /> Copy MoM
                </button>
                <button
                  type="button"
                  className="soft-pill-button compact"
                  disabled={!hasTranscript}
                  onClick={() => {
                    const md = formatMomMarkdown(activeMom)
                    const url = URL.createObjectURL(new Blob([md], { type: 'text/markdown' }))
                    const link = document.createElement('a')
                    link.href = url
                    link.download = `${title.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'meeting'}-mom.md`
                    link.click()
                    URL.revokeObjectURL(url)
                    onNotify('MoM Markdown downloaded.')
                  }}
                >
                  <Download size={13} /> .md
                </button>
              </div>
            </div>

            <div className="transcript-meta">
              <span><strong>Meeting:</strong> {activeMom.title}</span>
              <span><strong>Date:</strong> {activeMom.date}</span>
              <span className="language-pill">{activeMom.ai_generated ? 'AI MoM' : 'Auto MoM'}</span>
            </div>

            {activeMom.participants.length > 0 && (
              <div className="speaker-rename-bar">
                <span className="rename-hint">Participants:</span>
                {activeMom.participants.map((person, idx) => (
                  <span className={`speaker-chip ${SPEAKER_COLORS[idx % SPEAKER_COLORS.length]}`} key={`${person}-${idx}`}>
                    {person}
                  </span>
                ))}
              </div>
            )}
          </div>

          <div className="detail-section-card">
            <h3>Agenda &amp; Summary</h3>
            {activeMom.agenda && activeMom.agenda !== activeMom.summary && (
              <p className="recap-hint"><strong>Agenda:</strong> {activeMom.agenda}</p>
            )}
            <p className="recap-summary-text">{activeMom.summary}</p>
          </div>

          {activeMom.discussion_points.length > 0 && (
            <div className="detail-section-card">
              <h3>Key Discussion Points</h3>
              <ul className="recap-list">
                {activeMom.discussion_points.map((point, idx) => (
                  <li key={idx}>{point}</li>
                ))}
              </ul>
            </div>
          )}

          {activeMom.decisions.length > 0 && (
            <div className="detail-section-card">
              <h3>Decisions Made</h3>
              <ul className="recap-list">
                {activeMom.decisions.map((decision, idx) => (
                  <li key={idx}>{decision}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="detail-section-card">
            <h3>Action Items</h3>
            {activeMom.action_items.length > 0 ? (
              <div className="action-checklist">
                {activeMom.action_items.map((item, idx) => {
                  const key = `mom:${idx}:${item.task.slice(0, 40)}`
                  const checked = Boolean(actionItemsDone[key])
                  return (
                    <label className={`action-check-row ${checked ? 'done' : ''}`} key={key}>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={(event) =>
                          void onSaveMetadata({
                            action_items_done: { ...actionItemsDone, [key]: event.target.checked },
                          })
                        }
                      />
                      <span>
                        <strong>{item.owner}</strong> ({item.due}): {item.task}
                      </span>
                    </label>
                  )
                })}
              </div>
            ) : (
              <p className="muted-empty-text">No explicit action items recorded for this meeting.</p>
            )}
          </div>

          {activeMom.next_steps.length > 0 && (
            <div className="detail-section-card">
              <h3>Next Steps</h3>
              <ul className="recap-list">
                {activeMom.next_steps.map((step, idx) => (
                  <li key={idx}>{step}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {shareChannel && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget && !slackSending) {
              setShareChannel(null)
            }
          }}
        >
          <section className="edit-modal" role="dialog" aria-modal="true" aria-labelledby="share-dialog-title">
            <div className="modal-header">
              <div>
                <p className="eyebrow">{shareChannel === 'email' ? 'FOLLOW-UP EMAIL' : 'SLACK INTEGRATION'}</p>
                <h2 id="share-dialog-title">
                  {shareChannel === 'email' ? 'Send meeting follow-up email' : 'Share recap to Slack'}
                </h2>
              </div>
              <button
                type="button"
                className="icon-ghost-button"
                onClick={() => !slackSending && setShareChannel(null)}
                aria-label="Close"
              >
                <X size={18} />
              </button>
            </div>

            {shareChannel === 'email' ? (
              <>
                <label className="field-label">
                  To (optional, comma-separated)
                  <input
                    type="email"
                    multiple
                    value={emailTo}
                    onChange={(event) => setEmailTo(event.target.value)}
                    placeholder="teammate@company.com, lead@company.com"
                  />
                </label>
                <label className="field-label">
                  Subject
                  <input
                    value={emailSubject}
                    onChange={(event) => setEmailSubject(event.target.value)}
                    placeholder="Meeting follow-up subject"
                  />
                </label>
                <label className="field-label">
                  Email body
                  <textarea
                    rows={8}
                    value={emailBody}
                    onChange={(event) => setEmailBody(event.target.value)}
                  />
                </label>
                <div className="modal-footer">
                  <button
                    type="button"
                    className="soft-pill-button"
                    onClick={() => void copyText(`Subject: ${emailSubject}\n\n${emailBody}`, 'Follow-up email')}
                  >
                    <Copy size={13} /> Copy text
                  </button>
                  <div className="modal-footer-actions">
                    <button type="button" className="soft-pill-button" onClick={downloadEmailDraft}>
                      <Download size={13} /> Download .eml
                    </button>
                    <button type="button" className="teal-pill-button" onClick={launchMailClient}>
                      <Mail size={13} /> Open Gmail
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <>
                <label className="field-label">
                  Slack Incoming Webhook URL (saved locally on this device)
                  <input
                    type="url"
                    value={slackWebhook}
                    onChange={(event) => setSlackWebhook(event.target.value)}
                    placeholder="https://hooks.slack.com/services/T000/B000/XXXX"
                  />
                </label>
                <label className="field-label">
                  Slack recap message (mrkdwn)
                  <textarea
                    rows={8}
                    value={slackBody}
                    onChange={(event) => setSlackBody(event.target.value)}
                  />
                </label>
                <div className="modal-footer">
                  <button
                    type="button"
                    className="soft-pill-button"
                    onClick={() => void copyText(slackBody, 'Slack recap')}
                  >
                    <Copy size={13} /> Copy for Slack
                  </button>
                  <div className="modal-footer-actions">
                    <button type="button" className="soft-pill-button" onClick={() => setShareChannel(null)}>
                      Cancel
                    </button>
                    <button
                      type="button"
                      className="teal-pill-button"
                      disabled={slackSending || !slackBody.trim()}
                      onClick={() => void sendToSlackWebhook()}
                    >
                      <MessageSquare size={13} />
                      {slackSending ? 'Sending…' : slackWebhook.trim() ? 'Send to Slack' : 'Copy & Done'}
                    </button>
                  </div>
                </div>
              </>
            )}
          </section>
        </div>
      )}
    </section>
  )
}
