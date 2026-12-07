export type Theme = 'light' | 'dark'
export const THEME_KEY = 'rulz.theme'

interface Store { getItem(k: string): string | null; setItem(k: string, v: string): void }

/** Dark unless the classic UI's key says "light". */
export function readTheme(store?: Store | null): Theme {
  try {
    const s = store ?? (typeof localStorage === 'undefined' ? null : localStorage)
    return s?.getItem(THEME_KEY) === 'light' ? 'light' : 'dark'
  } catch {
    return 'dark'
  }
}

export function writeTheme(t: Theme, store?: Store | null): void {
  try {
    const s = store ?? (typeof localStorage === 'undefined' ? null : localStorage)
    s?.setItem(THEME_KEY, t)
  } catch {
    /* storage can be blocked; the theme still applies for this page */
  }
}

export function applyTheme(t: Theme): void {
  document.documentElement.setAttribute('data-theme', t)
}

export function otherTheme(t: Theme): Theme {
  return t === 'dark' ? 'light' : 'dark'
}
