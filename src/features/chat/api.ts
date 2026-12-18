import { apiRequest, apiRequestAllPages } from '../../services/api'
import type { ApiMessage } from '../../types/api'

export function listConversations(token: string) {
  return apiRequest<{
    items: Array<{ conversation_id: string }>
    pagination: { page_size: number; next_page_token: string | null; has_more: boolean }
  }>('/conversations', token)
}

export function createConversation(token: string, title: string) {
  return apiRequest<{ conversation_id: string }>('/conversations', token, {
    method: 'POST',
    body: JSON.stringify({ title }),
  })
}

export function listMessages(token: string, conversationId: string) {
  return apiRequestAllPages<ApiMessage>(`/conversations/${conversationId}/messages`, token)
}

export function sendQuestion(token: string, conversationId: string, message: string) {
  return apiRequest<{ job_id: string }>(`/conversations/${conversationId}/messages`, token, {
    method: 'POST',
    body: JSON.stringify({ message }),
  })
}
