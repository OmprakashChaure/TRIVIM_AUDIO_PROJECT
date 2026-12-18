import { useId } from 'react'

type TrivimLogoProps = {
  size?: number
  className?: string
}

export function TrivimLogo({ size = 20, className }: TrivimLogoProps) {
  const uid = useId().replace(/:/g, '')
  const sphereId = `trivim-sphere-${uid}`
  const bladeId = `trivim-blade-${uid}`

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <radialGradient id={sphereId} cx="38%" cy="32%" r="68%">
          <stop offset="0%" stopColor="#d7fb7b" />
          <stop offset="48%" stopColor="#58b62b" />
          <stop offset="100%" stopColor="#183d2a" />
        </radialGradient>
        <linearGradient id={bladeId} x1="12%" y1="6%" x2="88%" y2="94%">
          <stop offset="0%" stopColor="#b4ef27" />
          <stop offset="55%" stopColor="#58b62b" />
          <stop offset="100%" stopColor="#008b48" />
        </linearGradient>
      </defs>
      <circle cx="32" cy="34" r="10.5" fill={`url(#${sphereId})`} />
      <path
        d="M15.5 33.5C16.8 19.5 25.8 9 33.5 9C39.8 9 44 17 46 23.2C39.2 18.6 28.5 21.2 19.8 31.8L15.5 33.5Z"
        fill={`url(#${bladeId})`}
      />
      <path
        d="M51 39.8C47 50.2 35 53.2 26.5 52C20.5 51.2 15.2 47.4 14.5 44.5C23 47 34 45 43.5 34.5L51 39.8Z"
        fill={`url(#${bladeId})`}
      />
      <path
        d="M35.5 11.5C45.2 14.2 53.2 26 52 38C51.4 42.5 46.5 44 43 42.5C45.5 34 42 23 33.5 16L35.5 11.5Z"
        fill={`url(#${bladeId})`}
      />
    </svg>
  )
}
