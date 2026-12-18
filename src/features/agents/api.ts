import { apiRequest } from '../../services/api'

export type AgentToolUsed = {
  tool: string
  arguments?: Record<string, unknown>
  sensitive?: boolean
  status?: string
}

export type AgentPendingAction = {
  tool: string
  arguments: Record<string, unknown>
  reason?: string
}

export type AgentRunStatus = {
  agent_run_id: string
  conversation_id?: string | null
  status: 'queued' | 'running' | 'awaiting_approval' | 'completed' | 'failed'
  result: string | null
  tools_used: AgentToolUsed[]
  approval_status?: 'pending' | 'approved' | 'rejected' | null
  pending_action?: AgentPendingAction | null
  error: { code: string; message: string } | null
}

export function createAgentRun(token: string, task: string, conversationId?: string | null) {
  return apiRequest<{
    agent_run_id: string
    job_id: string
    conversation_id: string
    status: string
  }>('/agent/runs', token, {
    method: 'POST',
    body: JSON.stringify({
      task,
      ...(conversationId ? { conversation_id: conversationId } : {}),
    }),
  })
}

export function getAgentRun(token: string, agentRunId: string) {
  return apiRequest<AgentRunStatus>(`/agent/runs/${agentRunId}`, token)
}

export function approveAgentRun(token: string, agentRunId: string, decision: 'approve' | 'reject') {
  return apiRequest<{
    agent_run_id: string
    approval_status: 'approved' | 'rejected'
    status: string
    result: string
    tools_used: AgentToolUsed[]
    conversation_id: string
  }>(`/agent/runs/${agentRunId}/approval`, token, {
    method: 'POST',
    body: JSON.stringify({ decision }),
  })
}

export type UsageSummary = {
  window_days: number
  total_calls: number
  total_tokens: number
  total_audio_seconds: number
  total_estimated_cost_usd: number
  by_provider: Array<{
    provider: string
    calls: number
    input_units: number
    output_units: number
    estimated_cost_usd: number
  }>
  by_operation: Array<{
    operation: string
    calls: number
    estimated_cost_usd: number
  }>
}

export function getMyUsage(token: string, days = 30) {
  return apiRequest<UsageSummary>(`/users/me/usage?days=${days}`, token)
}

export function listAgentTools(token: string) {
  return apiRequest<{ tools: Array<{ name: string; description: string; sensitive: boolean }> }>('/agent/tools', token)
}
