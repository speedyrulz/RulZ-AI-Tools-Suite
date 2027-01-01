// The window: the rail, the page, dialogs and messages. State and rules live in store.ts and lib/.
import { useEffect, useSyncExternalStore } from 'react'
import { Upload } from 'lucide-react'
import { Dialogs } from './dialogs/Dialogs'
import { EnginePage } from './engine/EnginePage'
import { helperKey } from './helper/focus'
import { useTheme } from './hooks'
import { belongsToTarget, fromHelper, isTextField, upscaleCommand } from './keys'
import { Rail } from './Rail'
import { ResultsPage } from './results/ResultsPage'
import type { Store } from './store'
import { Toasts } from './ui/Toasts'
import { UpscalePage } from './upscale/UpscalePage'

/** Notes whether the focus last came from the mouse or from the keyboard. Space plays after a click on a button, but presses
 *  the button for someone who came to it with Tab. */
function useFocusBy(): void {
  useEffect(() => {
    const note = (by: 'mouse' | 'keys') => () => void (document.documentElement.dataset.focusBy = by)
    const mouse = note('mouse')
    const keys = note('keys')
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === 'Tab') keys()
    }
    window.addEventListener('pointerdown', mouse, true)
    window.addEventListener('keydown', onKey, true)
    return () => {
      window.removeEventListener('pointerdown', mouse, true)
      window.removeEventListener('keydown', onKey, true)
    }
  }, [])
}

function useKeys(store: Store): void {
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      const s = store.getState()
      if (e.defaultPrevented || s.dialog || s.page !== 'upscale') return
      const target = e.target as HTMLElement | null
      const command = upscaleCommand(e, store.boxOnStage() !== null && !target?.matches?.('[data-frames]'), s.adding)
      if (!command) return
      if (command.do === 'helper') {
        e.preventDefault()
        return helperKey(store)
      }
      if (target?.closest?.('.vu-helper') && !fromHelper(command)) return
      // Ctrl+Enter starts and Ctrl+S saves from anywhere, also out of a text box. Every other key belongs to the text while someone types.
      // So do Ctrl+Z and Ctrl+Y in the field of the helper after a message was sent: there is no word to take back in it, but what the helper did.
      const isBack = (command.do === 'undo' || command.do === 'redo') && target?.hasAttribute?.('data-untouched') === true
      const byMouse = document.documentElement.dataset.focusBy === 'mouse'
      if (command.do !== 'start' && command.do !== 'save' && !isBack && belongsToTarget(target, e.key, byMouse)) {
        // Enter makes the box, unless someone went to a button with Tab.
        if (command.do !== 'placeBox' || isTextField(target) || !byMouse) return
      }
      if (!s.project && command.do !== 'open') return
      e.preventDefault()
      store.command(command)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [store])
}

/** A file can be dropped anywhere on the window. */
function useDrop(store: Store): void {
  useEffect(() => {
    const files = (e: DragEvent): boolean => e.dataTransfer?.types.includes('Files') ?? false
    // A drag tells its place all the time, also when it is held still: silence means that it ended without a word.
    let quiet: ReturnType<typeof setTimeout> | undefined
    const mark = (on: boolean): void => {
      clearTimeout(quiet)
      store.setDropping(on)
      if (on) quiet = setTimeout(() => store.setDropping(false), 1000)
    }
    const over = (e: DragEvent): void => {
      if (!e.dataTransfer || !files(e)) return
      e.preventDefault()
      const open = store.getState().dialog !== null
      e.dataTransfer.dropEffect = open ? 'none' : 'copy'
      mark(!open)
    }
    const leave = (e: DragEvent): void => {
      if (e.relatedTarget === null) mark(false)
    }
    const drop = (e: DragEvent): void => {
      mark(false)
      if (!e.dataTransfer || !files(e)) return
      e.preventDefault()
      if (store.getState().dialog) return
      const [file, ...more] = [...e.dataTransfer.files]
      if (!file) return
      if (more.length > 0) store.info('Only the first file was opened. The app works on one file at a time.')
      void store.openDropped(file)
    }
    window.addEventListener('dragenter', over)
    window.addEventListener('dragover', over)
    window.addEventListener('dragleave', leave)
    window.addEventListener('drop', drop)
    return () => {
      clearTimeout(quiet)
      window.removeEventListener('dragenter', over)
      window.removeEventListener('dragover', over)
      window.removeEventListener('dragleave', leave)
      window.removeEventListener('drop', drop)
    }
  }, [store])
}

const TITLES = { upscale: 'RulZ Video Upscaler', results: 'Results - RulZ Video Upscaler', engine: 'Engine - RulZ Video Upscaler' }

export function App(props: { store: Store }): React.JSX.Element {
  const { store } = props
  const s = useSyncExternalStore(store.subscribe, store.getState)
  const theme = useTheme(s.app.settings.theme)
  useFocusBy()
  useKeys(store)
  useDrop(store)

  useEffect(() => {
    store.listen()
    store.handsOn = () => document.hasFocus() && document.activeElement?.closest('[data-stage], .vu-boxedit') != null
    const leave = (): void => store.leave()
    const hidden = (): void => {
      if (document.visibilityState === 'hidden') store.leave()
    }
    window.addEventListener('pagehide', leave)
    document.addEventListener('visibilitychange', hidden)
    return () => {
      store.dispose()
      window.removeEventListener('pagehide', leave)
      document.removeEventListener('visibilitychange', hidden)
    }
  }, [store])

  const name = s.app.source?.info.name
  useEffect(() => {
    document.title = s.page === 'upscale' && name ? `${name} - ${TITLES.upscale}` : TITLES[s.page]
  }, [s.page, name])

  return (
    <>
      <a className="vu-skip" href="#vu-page" onClick={(e) => { e.preventDefault(); document.getElementById('vu-page')?.focus() }}>Skip to the page</a>
      <Rail store={store} s={s} theme={theme} />
      <main id="vu-page" className="vu-content" tabIndex={-1}>
        {s.page === 'upscale' ? <UpscalePage store={store} s={s} /> : s.page === 'results' ? <ResultsPage store={store} s={s} /> : <EnginePage store={store} s={s} />}
      </main>
      {s.dropping && !s.dialog && <div className="vu-dropping" aria-hidden><p><Upload className="rz-icon" />Let go to open the file</p></div>}
      <Toasts store={store} toasts={s.toasts} />
      <Dialogs store={store} s={s} />
    </>
  )
}
