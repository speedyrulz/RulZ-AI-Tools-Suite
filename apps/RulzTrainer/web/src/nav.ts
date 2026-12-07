import { useEffect, useState } from 'react'

const EVENT = 'rulz:navigate'

export function usePath(): string {
  const [path, setPath] = useState(() => location.pathname)
  useEffect(() => {
    const on = () => setPath(location.pathname)
    window.addEventListener('popstate', on)
    window.addEventListener(EVENT, on)
    return () => {
      window.removeEventListener('popstate', on)
      window.removeEventListener(EVENT, on)
    }
  }, [])
  return path
}

export function navigate(href: string): void {
  if (location.pathname !== href) history.pushState(null, '', href)
  window.dispatchEvent(new Event(EVENT))
}
