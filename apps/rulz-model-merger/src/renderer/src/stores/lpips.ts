import { create } from 'zustand'
import type { LpipsInstallResult, LpipsStatus } from '@shared/scores'
import { errText, invoke } from '../lib/api'

/** How often a running install that this page did not start is asked about. */
const POLL_MS = 3000

interface LpipsStore {
  status: LpipsStatus | null
  installing: boolean
  result: LpipsInstallResult | null
  /** Reads the status. While an install runs that was started elsewhere (the Quantize page), asks again until it has ended. */
  load: () => Promise<void>
  install: () => Promise<void>
}

let timer: ReturnType<typeof setTimeout> | null = null

/** The LPIPS install of the Results page. It lives here, so leaving the page does not lose the install or its outcome. */
export const useLpips = create<LpipsStore>((set, get) => ({
  status: null,
  installing: false,
  result: null,

  load: async () => {
    if (timer) clearTimeout(timer)
    timer = null
    if (get().installing) return
    let status = get().status
    try {
      status = await invoke('lpips:status')
      if (get().installing) return
      set({ status })
    } catch {
      // Not known: the button stays, and the install itself says what is wrong.
    }
    if (!status?.busy) return
    if (timer) clearTimeout(timer)
    timer = setTimeout(() => void get().load(), POLL_MS)
  },

  install: async () => {
    if (get().installing) return
    set({ installing: true, result: null })
    let result: LpipsInstallResult
    try {
      result = await invoke('lpips:install')
    } catch (e) {
      result = { ok: false, message: errText(e), missing: [], output: '' }
    }
    set({ installing: false, result, ...(result.ok ? { status: { installed: true, busy: false } } : {}) })
    if (!result.ok) await get().load()
  }
}))
