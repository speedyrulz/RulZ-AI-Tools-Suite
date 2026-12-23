import { beforeEach, describe, expect, it, vi } from 'vitest'

// The app and the phone around it: links the app is started with, leaving the app while it starts, and the colour of
// the clock and battery icons.

const h = vi.hoisted(() => ({
  listeners: {} as Record<string, ((e: unknown) => void)[]>,
  launchUrl: '',
  active: true,
  bars: [] as unknown[],
  notified: [] as unknown[],
  /** While set, reading a stored setting waits for it. */
  reading: null as null | Promise<void>,
  phoneIsDark: false,
  phoneModeChanged: null as null | (() => void)
}))

vi.mock('@capacitor/core', () => ({
  Capacitor: { isNativePlatform: () => true },
  SystemBarsStyle: { Dark: 'DARK', Light: 'LIGHT', Default: 'DEFAULT' },
  SystemBars: { setStyle: async (o: unknown) => void h.bars.push(o) },
  registerPlugin: () =>
    new Proxy(
      {},
      {
        get: (_t, method) => async (o: unknown) => {
          if (method === 'notify') h.notified.push(o)
          return {}
        }
      }
    )
}))
vi.mock('@capacitor/app', () => ({
  App: {
    addListener: async (event: string, fn: (e: unknown) => void) => {
      ;(h.listeners[event] ??= []).push(fn)
      return { remove: async () => undefined }
    },
    getLaunchUrl: async () => (h.launchUrl ? { url: h.launchUrl } : undefined),
    getState: async () => ({ isActive: h.active })
  }
}))
vi.mock('@capacitor/local-notifications', () => ({ LocalNotifications: { checkPermissions: async () => ({ display: 'granted' }) } }))
vi.mock('@capacitor/preferences', () => ({
  Preferences: {
    get: async () => {
      await h.reading
      return { value: null }
    },
    set: async () => undefined
  }
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 5))
const fire = (event: string, e: unknown): void => (h.listeners[event] ?? []).forEach((fn) => fn(e))

/** What sessionStorage does: kept over a reload of the page, empty when the app starts anew. */
function newSession(): void {
  const kept = new Map<string, string>()
  vi.stubGlobal('sessionStorage', { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v) })
}

beforeEach(() => {
  vi.resetModules()
  Object.assign(h, { listeners: {}, launchUrl: '', active: true, bars: [], notified: [], reading: null, phoneIsDark: false, phoneModeChanged: null })
  newSession()
  vi.stubGlobal('document', { addEventListener: () => undefined, visibilityState: 'visible', documentElement: { classList: { toggle: () => undefined } } })
  vi.stubGlobal('window', {
    addEventListener: () => undefined,
    matchMedia: () => ({
      get matches() {
        return h.phoneIsDark
      },
      addEventListener: (_event: string, fn: () => void) => (h.phoneModeChanged = fn)
    })
  })
})

describe('the link the app was started with', () => {
  const link = 'rulzwriter://pair?host=100.1.1.1&token=old'
  const loadPage = async (seen: string[]): Promise<void> => {
    vi.resetModules()
    h.listeners = {}
    const { onPairingLink } = await import('../src/lib/native')
    onPairingLink((url) => seen.push(url))
    await tick()
  }

  it('is not opened again by a reload of the page', async () => {
    h.launchUrl = link
    const seen: string[] = []
    await loadPage(seen)
    await loadPage(seen)
    expect(seen).toEqual([link])
  })

  it('is opened again by a new start of the app, and links that come later still are after a reload', async () => {
    h.launchUrl = link
    const seen: string[] = []
    await loadPage(seen)
    newSession()
    await loadPage(seen)
    expect(seen).toEqual([link, link])
    await loadPage(seen)
    fire('appUrlOpen', { url: 'rulzwriter://capture' })
    expect(seen).toEqual([link, link, 'rulzwriter://capture'])
  })

  it('is opened when the page has no session storage', async () => {
    vi.stubGlobal('sessionStorage', undefined)
    h.launchUrl = link
    const seen: string[] = []
    await loadPage(seen)
    expect(seen).toEqual([link])
  })
})

describe('a job that finishes in the background', () => {
  const finishJob = async (): Promise<void> => {
    const { useJobs } = await import('../src/stores/jobs')
    const job = (status: string) => ({ id: 'a', folder: 'f', label: 'Continue', status, startedAt: 1, alt: 1, of: 1, progress: null }) as never
    useJobs.setState({ jobs: { a: job('writing') } })
    useJobs.setState({ jobs: { a: job('done') } })
    await tick()
  }

  it('is notified when the app was left before its settings were read', async () => {
    let read!: () => void
    h.reading = new Promise((r) => (read = r))
    const { useAlerts } = await import('../src/stores/alerts')
    const ready = useAlerts.getState().init()
    // Nobody listens yet, and the phone does not repeat the event.
    h.active = false
    fire('appStateChange', { isActive: false })
    read()
    await ready
    await finishJob()
    expect(h.notified).toHaveLength(1)
  })

  it('is not notified while the app is on screen', async () => {
    const { useAlerts } = await import('../src/stores/alerts')
    await useAlerts.getState().init()
    await finishJob()
    expect(h.notified).toHaveLength(0)
  })
})

describe('the icons in the status bar', () => {
  const webView = (version: number, android = 16): unknown => vi.stubGlobal('navigator', { userAgent: `Mozilla/5.0 (Linux; Android ${android}; wv) AppleWebKit/537.36 Chrome/${version}.0.0.0 Mobile Safari/537.36` })

  it("follow the app's look, not the phone's", async () => {
    webView(140)
    const { useApp } = await import('../src/stores/app')
    await useApp.getState().init()
    expect(h.bars).toEqual([{ style: 'DARK' }])
    await useApp.getState().setTheme('light')
    expect(h.bars.at(-1)).toEqual({ style: 'LIGHT' })
  })

  it('follow the phone when the look is the same as the phone', async () => {
    webView(140)
    const { useApp } = await import('../src/stores/app')
    await useApp.getState().setTheme('system')
    expect(h.bars.at(-1)).toEqual({ style: 'LIGHT' })
    h.phoneIsDark = true
    h.phoneModeChanged?.()
    expect(h.bars.at(-1)).toEqual({ style: 'DARK' })
  })

  it('are left to the phone when the WebView does not draw behind them', async () => {
    webView(139)
    const { useApp } = await import('../src/stores/app')
    await useApp.getState().setTheme('light')
    expect(h.bars).toEqual([])
  })

  it('are left to the phone before Android 15, where the page is not behind them with any WebView', async () => {
    webView(150, 14)
    const { useApp } = await import('../src/stores/app')
    await useApp.getState().setTheme('dark')
    expect(h.bars).toEqual([])
    webView(150, 15)
    await useApp.getState().setTheme('dark')
    expect(h.bars).toEqual([{ style: 'DARK' }])
  })
})

describe('the phone log', () => {
  it('is not sent the calls between the page and the phone, which hold the whole text of the drafts', async () => {
    const { default: config } = await import('../capacitor.config')
    expect(config.android?.loggingBehavior).toBe('none')
    // One at the top would be read only where this one is missing.
    expect(config.loggingBehavior).toBeUndefined()
  })
})
