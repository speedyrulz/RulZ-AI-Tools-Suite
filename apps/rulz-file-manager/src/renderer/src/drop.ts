// Files dragged into the window: which folder they would go to, and what happens when they are let go.
import { useEffect } from 'react'
import type { FileManagerStore, FMState } from './store'

/** A folder of the sidebar or the list under the pointer, else the open folder; null where nothing can be dropped. */
export function dropTarget(el: Pick<Element, 'closest'> | null, s: Pick<FMState, 'folder' | 'loading' | 'rows' | 'search' | 'error' | 'dialog' | 'settingsOpen'>): string | null {
  if (!el || s.dialog || s.settingsOpen) return null
  const side = el.closest<HTMLElement>('[data-drop]')?.dataset.drop
  if (side) return side
  // while another folder is being opened, the list still shows the old one
  if (s.error || s.loading || !el.closest('#fm-list')) return null
  const path = el.closest<HTMLElement>('[data-path]')?.dataset.path
  if (path && s.rows.some((r) => r.path === path && r.isFolder)) return path
  return s.search ? null : s.folder // search results are from many folders
}

export function useDrop(store: FileManagerStore): void {
  useEffect(() => {
    const hasFiles = (e: DragEvent): boolean => e.dataTransfer?.types.includes('Files') ?? false
    const targetOf = (e: DragEvent): string | null => dropTarget(e.target instanceof Element ? e.target : null, store.getState())
    // a drag tells its place all the time, also when it is held still: silence means that it ended without a word
    let quiet: ReturnType<typeof setTimeout> | undefined
    const mark = (target: string | null): void => {
      clearTimeout(quiet)
      store.dropOver(target)
      if (target !== null) quiet = setTimeout(() => store.dropOver(null), 1000)
    }
    const over = (e: DragEvent): void => {
      if (!e.dataTransfer || !hasFiles(e)) return
      e.preventDefault()
      const target = targetOf(e)
      // never "move": the app that the files come from would then delete them itself
      e.dataTransfer.dropEffect = target === null ? 'none' : 'copy'
      mark(target)
    }
    const leave = (e: DragEvent): void => {
      if (e.relatedTarget === null) mark(null)
    }
    const drop = (e: DragEvent): void => {
      mark(null)
      if (!e.dataTransfer || !hasFiles(e)) return
      e.preventDefault()
      const target = targetOf(e)
      if (target !== null) void store.drop([...e.dataTransfer.files], target)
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
