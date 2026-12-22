import { useEffect, useState } from 'react'
import { rememberAddress } from './router'

const EVENT = 'rulz:navigate'

// Every address the app shows is remembered for its place's tab (router.ts tabHref): the first one, each in-app move,
// and the browser's back / forward.
const remember = () => rememberAddress(location.pathname, location.search)
if (typeof window !== 'undefined') {
  remember()
  window.addEventListener('popstate', remember)
  window.addEventListener(EVENT, remember)
}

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
  if (location.pathname + location.search !== href) history.pushState(null, '', href)
  window.dispatchEvent(new Event(EVENT))
}
