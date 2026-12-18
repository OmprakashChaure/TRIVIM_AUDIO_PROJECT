import { apiRequest } from '../../services/api'
import type { ApiUser, ApiUserProvider, ApiUserSttProvider } from '../../types/api'

export type AuthSession = { access_token: string; user: ApiUser }

export function authenticate(email: string, password: string, mode: 'login' | 'register') {
  return apiRequest<AuthSession>(mode === 'login' ? '/auth/login' : '/auth/register', undefined, {
    method: 'POST',
    body: JSON.stringify({ email, password }),
  })
}

export function getCurrentUser(token: string) {
  return apiRequest<ApiUser>('/auth/me', token)
}

export function updateExternalConsent(token: string, enabled: boolean) {
  return apiRequest<ApiUser>('/users/me/consent', token, {
    method: 'PATCH',
    body: JSON.stringify({ external_processing_consent: enabled }),
  })
}

export function signOut(token: string) {
  return apiRequest('/auth/logout', token, { method: 'POST' })
}

export function listMyLlmProviders(token: string) {
  return apiRequest<ApiUserProvider[]>('/users/me/llm/providers', token)
}

export function updateMyLlmConfig(
  token: string,
  payload: {
    provider: ApiUserProvider['provider']
    model?: string
    api_key?: string
    clear_api_key?: boolean
    enabled?: boolean
  },
) {
  return apiRequest<ApiUserProvider[]>('/users/me/llm/config', token, {
    method: 'PATCH',
    body: JSON.stringify(payload),
  })
}

export function deleteMyLlmKey(token: string, provider: ApiUserProvider['provider']) {
  return apiRequest<ApiUserProvider[]>(`/users/me/llm/keys/${provider}`, token, {
    method: 'DELETE',
  })
}

export function listMySttProviders(token: string) {
  return apiRequest<ApiUserSttProvider[]>('/users/me/stt/providers', token)
}

export function updateMySttConfig(
  token: string,
  payload: {
    provider: ApiUserSttProvider['provider']
    model?: string
    api_key?: string
    clear_api_key?: boolean
  },
) {
  return apiRequest<ApiUserSttProvider[]>('/users/me/stt/config', token, {
    method: 'PATCH',
    body: JSON.stringify(payload),
  })
}

export function deleteMySttKey(token: string, provider: ApiUserSttProvider['provider']) {
  return apiRequest<ApiUserSttProvider[]>(`/users/me/stt/keys/${provider}`, token, {
    method: 'DELETE',
  })
}
