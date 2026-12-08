import { useEffect, useState } from 'react'

/** True while the media query matches (re-renders when it changes). */
export function useMedia(query: string): boolean {
  const [m, setM] = useState(() => (typeof matchMedia === 'undefined' ? false : matchMedia(query).matches))
  useEffect(() => {
    const mq = matchMedia(query)
    const on = () => setM(mq.matches)
    on()
    mq.addEventListener('change', on)
    return () => mq.removeEventListener('change', on)
  }, [query])
  return m
}

export const PHONE_QUERY = '(max-width: 699.98px)'
