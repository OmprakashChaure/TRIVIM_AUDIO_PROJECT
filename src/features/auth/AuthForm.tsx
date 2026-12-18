import type { FormEvent } from 'react'

type AuthFormProps = {
  email: string
  password: string
  mode: 'login' | 'register'
  busy: boolean
  onEmailChange: (email: string) => void
  onPasswordChange: (password: string) => void
  onModeChange: () => void
  onSubmit: (event: FormEvent<HTMLFormElement>) => void
}

export function AuthForm({
  email,
  password,
  mode,
  busy,
  onEmailChange,
  onPasswordChange,
  onModeChange,
  onSubmit,
}: AuthFormProps) {
  return (
    <form onSubmit={onSubmit}>
      <label className="field-label">
        Email address
        <input
          type="email"
          autoComplete="email"
          required
          value={email}
          onChange={(event) => onEmailChange(event.target.value)}
          placeholder="you@example.com"
        />
      </label>
      <label className="field-label">
        Password
        <input
          type="password"
          autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
          minLength={mode === 'register' ? 10 : 1}
          required
          value={password}
          onChange={(event) => onPasswordChange(event.target.value)}
          placeholder={mode === 'register' ? 'At least 10 characters' : 'Your password'}
        />
      </label>
      <div className="settings-data-actions">
        <button className="button-primary" type="submit" disabled={busy}>
          {busy ? 'Connecting…' : mode === 'login' ? 'Sign in' : 'Create account'}
        </button>
        <button className="text-button" type="button" onClick={onModeChange}>
          {mode === 'login' ? 'Create account' : 'I already have an account'}
        </button>
      </div>
    </form>
  )
}
