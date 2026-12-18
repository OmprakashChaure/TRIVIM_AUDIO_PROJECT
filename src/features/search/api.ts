import { apiRequest } from '../../services/api'
import type { ApiMemory } from '../../types/api'

export function searchMemories(token: string, query: string) {
  return apiRequest<{ results: ApiMemory[] }>('/memories/search', token, {
    method: 'POST',
    body: JSON.stringify({ query, top_k: 20 }),
  })
}
