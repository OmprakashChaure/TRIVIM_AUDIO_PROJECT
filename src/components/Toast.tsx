import { Check, X } from 'lucide-react'

type ToastProps = {
  message: string
  onDismiss: () => void
}

export function Toast({ message, onDismiss }: ToastProps) {
  return (
    <div className="toast">
      <Check size={16} />
      {message}
      <button onClick={onDismiss} aria-label="Dismiss">
        <X size={15} />
      </button>
    </div>
  )
}
