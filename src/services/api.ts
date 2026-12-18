const ENV_API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1').replace(/\/$/, '')

export function getApiBase(): string {
  if (typeof window !== 'undefined') {
    const desktopApiBase = (window as Window & { memoDesktop?: { apiBase?: string | null } }).memoDesktop?.apiBase
    if (desktopApiBase) {
      return desktopApiBase.replace(/\/+$/, '')
    }
  }
  return ENV_API_BASE
}

export const API_BASE = getApiBase()

export type { ApiMemory, ApiMessage, ApiRecording, ApiUser } from '../types/api'

type Envelope<T> = { success: boolean; data: T; error?: { message?: string } }

type ApiPage<T> = {
  items: T[]
  pagination: { next_page_token: string | null }
}

export async function apiRequest<T>(
  path: string,
  token?: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers)
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (options.body && !(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  const response = await fetch(`${getApiBase()}${path}`, { ...options, headers })
  if (response.status === 401 && token) {
    window.dispatchEvent(new Event('memo:unauthorized'))
  }
  let body: Envelope<T>
  try {
    body = await response.json() as Envelope<T>
  } catch {
    throw new Error(`The backend returned an invalid response (${response.status}).`)
  }
  if (!response.ok || !body.success) {
    throw new Error(body.error?.message || `Request failed (${response.status}).`)
  }
  return body.data
}

export async function apiRequestAllPages<T>(path: string, token: string): Promise<T[]> {
  const items: T[] = []
  let pageToken: string | null = null
  do {
    const query = new URLSearchParams({ page_size: '100' })
    if (pageToken) query.set('page_token', pageToken)
    const separator = path.includes('?') ? '&' : '?'
    const page = await apiRequest<ApiPage<T>>(`${path}${separator}${query}`, token)
    items.push(...page.items)
    pageToken = page.pagination.next_page_token
  } while (pageToken !== null)
  return items
}

export async function downloadApiFile(path: string, token: string): Promise<Blob> {
  const response = await fetch(`${getApiBase()}${path}`, { headers: { Authorization: `Bearer ${token}` } })
  if (!response.ok) {
    if (response.status === 401) window.dispatchEvent(new Event('memo:unauthorized'))
    let body: Envelope<unknown>
    try {
      body = await response.json() as Envelope<unknown>
    } catch {
      throw new Error(`The backend returned an invalid response (${response.status}).`)
    }
    throw new Error(body.error?.message || `Download failed (${response.status}).`)
  }
  return response.blob()
}

