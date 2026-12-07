import { writeFileSync } from 'node:fs'

// No runtime import of electron here: globalShortcut comes in as functions, so tests can load this file.

/** Shown under the Settings dialog's shortcut field when the key combination can't be registered. */
export const HOTKEY_TAKEN = 'Another program already uses that key combination. Choose another.'

export interface QuickKeyOptions {
  /** May register a global shortcut at all (see hotkeyAllowed in tray.ts). Otherwise the key goes to the preview file. */
  allowed: boolean
  /** globalShortcut.register: false (or a throw) when another program has the combination. */
  register(accelerator: string, onPress: () => void): boolean
  unregister(accelerator: string): void
  /** The shortcut was pressed. */
  onPress(): void
  /** hotkey-preview.json: the key a run that may not register would have registered. Null: write nothing. */
  previewFile: string | null
  log(message: string): void
  writeFile?(path: string, text: string): void
}

/**
 * The quick-launch shortcut. Registered only once the launcher stays (window or resident mode, never a headless start
 * from the jump list); a change from Settings keeps the old key when the new one can't be had.
 */
export class QuickKey {
  private registered: string | null = null
  private active = false
  private failed: string | null = null
  private readonly write: (path: string, text: string) => void

  constructor(private readonly o: QuickKeyOptions) {
    this.write = o.writeFile ?? ((path, text) => writeFileSync(path, text, 'utf8'))
  }

  /** The saved key could not be registered at start-up: the text for the Settings dialog (the setting is kept). */
  error(): string | null {
    return this.failed
  }

  /** Starts with the saved key (at most once). */
  start(key: string | null): void {
    if (this.active) return
    this.active = true
    this.failed = null
    if (!key) return
    if (!this.take(key)) {
      this.failed = HOTKEY_TAKEN
      this.o.log(`The quick-launch shortcut ${key} could not be registered.`)
    }
  }

  /**
   * A new key from Settings (null: none). True when it may be saved: registered, or nothing to register yet. False:
   * another program has it; the old key is registered again and must stay saved.
   */
  change(next: string | null): boolean {
    if (!this.active) return true
    if (next !== null && next === this.registered) return true
    if (!next) {
      this.drop()
      this.failed = null
      if (!this.o.allowed) this.preview(null)
      return true
    }
    // The new key first, the old one let go only once the new one is held: a refused key leaves the old one working
    // (letting it go first would give another program the moment to take it).
    const old = this.registered
    if (!this.take(next)) return false
    if (old && this.o.allowed) {
      try {
        this.o.unregister(old)
      } catch (e) {
        this.o.log(`globalShortcut.unregister(${old}) failed: ${e instanceof Error ? e.message : String(e)}`)
      }
    }
    this.failed = null
    return true
  }

  /** At quit (globalShortcut.unregisterAll does the same; this keeps the state right). */
  stop(): void {
    this.drop()
    this.active = false
  }

  private take(key: string): boolean {
    if (!this.o.allowed) {
      this.preview(key)
      this.registered = key
      return true
    }
    let ok = false
    try {
      ok = this.o.register(key, () => this.o.onPress())
    } catch (e) {
      this.o.log(`globalShortcut.register(${key}) failed: ${e instanceof Error ? e.message : String(e)}`)
      ok = false
    }
    if (ok) this.registered = key
    return ok
  }

  private drop(): void {
    const key = this.registered
    this.registered = null
    if (!key || !this.o.allowed) return
    try {
      this.o.unregister(key)
    } catch (e) {
      this.o.log(`globalShortcut.unregister(${key}) failed: ${e instanceof Error ? e.message : String(e)}`)
    }
  }

  private preview(key: string | null): void {
    const file = this.o.previewFile
    if (!file) return
    try {
      this.write(file, JSON.stringify({ key, registered: false, reason: 'Not the installed launcher on its own profile; set RULZ_TEST_HOTKEY=1 to register.' }, null, 2))
    } catch (e) {
      this.o.log(`Couldn't write ${this.o.previewFile}: ${e instanceof Error ? e.message : String(e)}`)
    }
  }
}
