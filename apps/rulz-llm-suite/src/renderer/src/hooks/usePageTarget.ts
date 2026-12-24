// A clicked notification: main names a page and what to open there; the page takes it from the app store once it is up.
import { useEffect } from 'react'
import type { NotifyPage, NotifyTarget } from '@shared/notify'
import { useApp } from '../stores/app'
import { goTo } from './useShortcuts'

export function openTarget(target: NotifyTarget): void {
  goTo(target.page)
  // After the page change, which forgets a target that nobody took.
  useApp.setState({ pageTarget: target })
}

/** Runs `open` once for a target of this page, also when the page is already on screen. */
export function usePageTarget(page: NotifyPage, open: (target: NotifyTarget) => void): void {
  const target = useApp((s) => s.pageTarget)
  useEffect(() => {
    if (target?.page !== page || useApp.getState().pageTarget !== target) return
    useApp.setState({ pageTarget: null })
    open(target)
  }, [target])
}
