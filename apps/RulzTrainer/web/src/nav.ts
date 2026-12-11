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

/** The query string of the address ("?runs=..."), followed like the path. */
export function useSearch(): string {
  const [s, setS] = useState(() => location.search)
  useEffect(() => {
    const on = () => setS(location.search)
    window.addEventListener('popstate', on)
    window.addEventListener(EVENT, on)
    return () => {
      window.removeEventListener('popstate', on)
      window.removeEventListener(EVENT, on)
    }
  }, [])
  return s
}

/** Change the address without a new history entry (the Compare page's runs and slots). */
export function replaceAddress(href: string): void {
  history.replaceState(null, '', href)
  window.dispatchEvent(new Event(EVENT))
}

export function navigate(href: string): void {
  if (location.pathname !== href) history.pushState(null, '', href)
  window.dispatchEvent(new Event(EVENT))
}
