import { apiRequest, apiRequestAllPages } from '../../services/api'
import type { ApiMemory } from '../../types/api'

export function listMemories(token: string) {
  return apiRequestAllPages<ApiMemory>('/memories', token).then((items) => ({ items }))
}

export function createMemory(
  token: string,
  memory: { title: string; content: string; summary: string; memory_type: string },
) {
  return apiRequest<ApiMemory>('/memories', token, { method: 'POST', body: JSON.stringify(memory) })
}

export function updateMemory(token: string, memoryId: string, patch: { title: string; content: string; summary: string }) {
  return apiRequest(`/memories/${memoryId}`, token, { method: 'PATCH', body: JSON.stringify(patch) })
}

export function deleteMemory(token: string, memoryId: string) {
  return apiRequest(`/memories/${memoryId}`, token, { method: 'DELETE' })
}

export function reindexMemory(token: string, memoryId: string) {
  return apiRequest<{ memory_id: string; job_id: string; status: string }>(
    `/memories/${memoryId}/reindex`,
    token,
    { method: 'POST' },
  )
}
