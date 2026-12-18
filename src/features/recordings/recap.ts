import type { ApiMeetingMom, ApiTranscriptSegment, MeetingTemplate } from '../../types/api'

export type SpeakerStat = {
  speakerKey: string
  label: string
  turns: number
  words: number
  sharePercent: number
}

export type MeetingRecap = {
  summary: string
  highlights: string[]
  decisions: string[]
  actionItems: string[]
  speakerStats: SpeakerStat[]
  isAiGenerated: boolean
}

export const TEMPLATE_LABELS: Record<MeetingTemplate, string> = {
  executive: 'Executive Brief',
  one_on_one: '1-on-1 Check-in',
  sales: 'Client / Sales Call',
  standup: 'Daily Standup',
  lecture: 'Lecture / Study Notes',
}

export function resolveSpeakerLabel(
  speakerId: string | null | undefined,
  speakerNames: Record<string, string> = {},
): string {
  if (!speakerId) return 'Unknown speaker'
  const custom = speakerNames[speakerId]?.trim()
  if (custom) return custom
  const match = speakerId.match(/\d+/)
  return match ? `Speaker ${match[0]}` : speakerId
}

export function formatTimestamp(seconds: number): string {
  const safe = Math.max(0, Math.floor(seconds))
  return `${String(Math.floor(safe / 60)).padStart(2, '0')}:${String(safe % 60).padStart(2, '0')}`
}

export function buildMeetingRecap(params: {
  fullText: string
  segments: ApiTranscriptSegment[]
  speakerNames?: Record<string, string>
  template?: MeetingTemplate
  linkedMemories?: Array<{
    summary: string
    decisions?: string[]
    action_items?: string[]
    topics?: string[]
  }>
}): MeetingRecap {
  const { fullText, segments, speakerNames = {}, linkedMemories = [] } = params

  const speakerCounts = new Map<string, { turns: number; words: number }>()
  for (const seg of segments) {
    const key = seg.speaker_id || 'unknown'
    const words = seg.text.trim().split(/\s+/).filter(Boolean).length
    const prev = speakerCounts.get(key) || { turns: 0, words: 0 }
    speakerCounts.set(key, { turns: prev.turns + 1, words: prev.words + words })
  }
  const totalWords = Array.from(speakerCounts.values()).reduce((sum, item) => sum + item.words, 0) || 1
  const speakerStats: SpeakerStat[] = Array.from(speakerCounts.entries()).map(([key, stat]) => ({
    speakerKey: key,
    label: key === 'unknown' ? 'Unknown speaker' : resolveSpeakerLabel(key, speakerNames),
    turns: stat.turns,
    words: stat.words,
    sharePercent: Math.round((stat.words / totalWords) * 100),
  }))

  const aiDecisions = linkedMemories.flatMap((m) => m.decisions || []).filter(Boolean)
  const aiActions = linkedMemories.flatMap((m) => m.action_items || []).filter(Boolean)
  const aiSummary = linkedMemories.find((m) => m.summary)?.summary?.trim()

  if (aiSummary && (aiDecisions.length || aiActions.length || linkedMemories.length)) {
    return {
      summary: aiSummary,
      highlights: linkedMemories.map((m) => m.summary).filter(Boolean).slice(0, 5),
      decisions: Array.from(new Set(aiDecisions)),
      actionItems: Array.from(new Set(aiActions)),
      speakerStats,
      isAiGenerated: true,
    }
  }

  const rawText = (fullText || segments.map((s) => s.text).join(' ')).trim()
  if (!rawText) {
    return {
      summary: 'No transcript has been generated for this recording yet.',
      highlights: [],
      decisions: [],
      actionItems: [],
      speakerStats,
      isAiGenerated: false,
    }
  }

  const sentences = rawText
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 8)

  const actionPattern = /\b(will|need to|needs to|should|must|action|follow up|send|share|schedule|review|prepare|deadline|by friday|by monday|tomorrow|next week|todo)\b/i
  const decisionPattern = /\b(decided|agreed|approved|confirmed|chosen|prioritize|finalized|plan is|going with)\b/i

  const actionItems = sentences.filter((s) => actionPattern.test(s)).slice(0, 6)
  const decisions = sentences.filter((s) => decisionPattern.test(s) && !actionItems.includes(s)).slice(0, 5)
  const highlights = sentences.slice(0, 4)

  const summary =
    highlights.length > 0
      ? highlights.slice(0, 2).join(' ')
      : rawText.slice(0, 280)

  return {
    summary,
    highlights,
    decisions,
    actionItems,
    speakerStats,
    isAiGenerated: false,
  }
}

export function formatFollowUpEmail(params: {
  title: string
  date: string
  recap?: MeetingRecap
  mom?: ApiMeetingMom
  notes?: string
}): string {
  const { title, date, recap, mom, notes } = params
  if (mom) {
    const meetingTitle = mom.title || title
    const meetingDate = mom.date || date
    const lines: string[] = [
      `Subject: Minutes of Meeting (MoM): ${meetingTitle} (${meetingDate})`,
      '',
      'Hi team,',
      '',
      'Please find the Minutes of Meeting (MoM) below:',
      '',
      `Meeting: ${meetingTitle}`,
      `Date: ${meetingDate}`,
    ]
    if (mom.participants.length) {
      lines.push(`Participants: ${mom.participants.join(', ')}`)
    }
    if (mom.agenda && mom.agenda !== mom.summary) {
      lines.push('', 'Agenda:', mom.agenda)
    }
    if (mom.summary) {
      lines.push('', 'MoM Overview:', mom.summary)
    }
    if (mom.discussion_points.length) {
      lines.push('', 'Key Discussion Points:', ...mom.discussion_points.map((item) => `- ${item}`))
    }
    if (mom.decisions.length) {
      lines.push('', 'Decisions Made:', ...mom.decisions.map((item) => `- ${item}`))
    }
    if (mom.action_items.length) {
      lines.push(
        '',
        'Action Items:',
        ...mom.action_items.map((item) => `- [ ] ${item.owner} (${item.due}): ${item.task}`),
      )
    }
    if (mom.next_steps.length) {
      lines.push('', 'Next Steps:', ...mom.next_steps.map((item) => `- ${item}`))
    }
    if (notes?.trim()) {
      lines.push('', 'Additional Notes:', notes.trim())
    }
    lines.push('', 'Best regards,')
    return lines.join('\n')
  }

  const lines: string[] = [
    `Subject: Minutes of Meeting (MoM): ${title} (${date})`,
    '',
    'Hi team,',
    '',
    'Please find the Minutes of Meeting (MoM) below:',
    '',
    'MoM Overview:',
    recap?.summary || '',
  ]
  if (recap?.decisions.length) {
    lines.push('', 'Decisions Made:', ...recap.decisions.map((item) => `- ${item}`))
  }
  if (recap?.actionItems.length) {
    lines.push('', 'Action Items:', ...recap.actionItems.map((item) => `- [ ] ${item}`))
  }
  if (notes?.trim()) {
    lines.push('', 'Additional Notes:', notes.trim())
  }
  lines.push('', 'Best regards,')
  return lines.join('\n')
}

export function formatSlackRecap(params: {
  title: string
  date: string
  recap: MeetingRecap
}): string {
  const { title, date, recap } = params
  const lines: string[] = [`*${title}* (${date})`, '', `*Summary:* ${recap.summary}`]
  if (recap.decisions.length) {
    lines.push('', '*Decisions:*', ...recap.decisions.map((d) => `• ${d}`))
  }
  if (recap.actionItems.length) {
    lines.push('', '*Next Steps:*', ...recap.actionItems.map((a) => `☐ ${a}`))
  }
  return lines.join('\n')
}

export function formatMarkdownExport(params: {
  title: string
  date: string
  duration: string
  language: string | null
  recap: MeetingRecap
  notes?: string
  segments: ApiTranscriptSegment[]
  fullText: string
  speakerNames: Record<string, string>
}): string {
  const { title, date, duration, language, recap, notes, segments, fullText, speakerNames } = params
  const lines: string[] = [
    `# ${title}`,
    '',
    `- **Date:** ${date}`,
    `- **Duration:** ${duration}`,
    `- **Language:** ${language ? language.toUpperCase() : 'Auto'}`,
    '',
    '## Summary',
    recap.summary,
  ]
  if (recap.decisions.length) {
    lines.push('', '## Key Decisions', ...recap.decisions.map((d) => `- ${d}`))
  }
  if (recap.actionItems.length) {
    lines.push('', '## Action Items', ...recap.actionItems.map((a) => `- [ ] ${a}`))
  }
  if (notes?.trim()) {
    lines.push('', '## Notes', notes.trim())
  }
  lines.push('', '## Transcript')
  if (segments.length) {
    for (const seg of segments) {
      const label = resolveSpeakerLabel(seg.speaker_id, speakerNames)
      lines.push(`- **[${formatTimestamp(seg.start_time)}] ${label}:** ${seg.text}`)
    }
  } else {
    lines.push(fullText || '_No transcript yet._')
  }
  return lines.join('\n')
}

export function buildMeetingMom(params: {
  title: string
  date: string
  recap: MeetingRecap
  savedMom?: ApiMeetingMom | null
  linkedMemories?: Array<{
    title: string
    summary: string
  }>
}): ApiMeetingMom {
  const { title, date, recap, savedMom, linkedMemories = [] } = params
  if (savedMom && (savedMom.summary || savedMom.discussion_points?.length || savedMom.decisions?.length)) {
    const rawAgenda = savedMom.agenda as unknown
    const agendaText = Array.isArray(rawAgenda)
      ? rawAgenda.map((item) => String(item).trim()).filter(Boolean).join('; ')
      : typeof rawAgenda === 'string' && rawAgenda.startsWith('[') && rawAgenda.endsWith(']')
        ? rawAgenda.slice(1, -1).replace(/['"]/g, '').trim()
        : String(rawAgenda || savedMom.summary || '')
    return {
      title: savedMom.title || title,
      date: savedMom.date || date,
      agenda: agendaText || savedMom.summary,
      participants: savedMom.participants?.length
        ? savedMom.participants
        : recap.speakerStats.map((s) => s.label),
      summary: savedMom.summary || recap.summary,
      discussion_points: savedMom.discussion_points || [],
      decisions: savedMom.decisions || [],
      action_items: savedMom.action_items || [],
      next_steps: savedMom.next_steps || [],
      ai_generated: savedMom.ai_generated ?? true,
    }
  }

  const participants = recap.speakerStats.length
    ? recap.speakerStats.map((s) => `${s.label} (${s.sharePercent}%)`)
    : ['Participant(s) in recording']
  const discussionPoints = linkedMemories.length
    ? linkedMemories.map((m) => `${m.title}: ${m.summary}`).slice(0, 8)
    : recap.highlights

  return {
    title,
    date,
    agenda: recap.summary.slice(0, 220),
    participants,
    summary: recap.summary,
    discussion_points: discussionPoints,
    decisions: recap.decisions,
    action_items: recap.actionItems.map((task) => ({ owner: 'Unassigned', task, due: 'TBD' })),
    next_steps: recap.actionItems.slice(0, 5),
    ai_generated: false,
  }
}

export function formatMomMarkdown(mom: ApiMeetingMom): string {
  const lines: string[] = [
    `# Minutes of Meeting (MoM): ${mom.title}`,
    '',
    `- **Date:** ${mom.date}`,
    `- **Participants:** ${mom.participants.join(', ') || 'N/A'}`,
    '',
    '## Agenda',
    mom.agenda || mom.summary,
    '',
    '## Summary',
    mom.summary,
  ]
  if (mom.discussion_points.length) {
    lines.push('', '## Key Discussion Points', ...mom.discussion_points.map((p) => `- ${p}`))
  }
  if (mom.decisions.length) {
    lines.push('', '## Decisions Made', ...mom.decisions.map((d) => `- ${d}`))
  }
  if (mom.action_items.length) {
    lines.push(
      '',
      '## Action Items',
      ...mom.action_items.map((a) => `- [ ] **${a.owner}** (${a.due}): ${a.task}`),
    )
  }
  if (mom.next_steps.length) {
    lines.push('', '## Next Steps', ...mom.next_steps.map((s) => `- ${s}`))
  }
  return lines.join('\n')
}
