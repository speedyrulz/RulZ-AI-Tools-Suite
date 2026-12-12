// The data hooks of the Compare extras (phase 4, release 4d): one GET read when its address changes, a GET followed until
// it says it is over (an averaging job, a scoring, an upload), and a POST check made once its body has stood still.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { errMsg } from './extrasModel'
import { CHECK_MS, Debounce } from './testsModel'

export interface Fetched<T> { data: T | null; error: string | null; status: number | null; loading: boolean; reload: () => void }

/** A GET read when `url` changes (null: nothing). The answer belongs to its address: after a change the old one is not shown. */
export function useJson<T>(url: string | null): Fetched<T> {
  const [st, setSt] = useState<{ url: string; key: string; data: T | null; error: string | null; status: number | null }>({ url: '', key: '', data: null, error: null, status: null })
  const [again, setAgain] = useState(0)
  const key = url == null ? '' : `${url}|${again}`
  useEffect(() => {
    if (url == null) return
    let dead = false
    getJson<T>(url)
      .then((d) => { if (!dead) setSt({ url, key, data: d, error: null, status: 200 }) })
      .catch((e: unknown) => { if (!dead) setSt({ url, key, data: null, error: errMsg(e), status: e instanceof ApiError ? e.status : null }) })
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  const mine = url != null && st.key === key
  // a read again of the same address keeps the old answer on screen until the new one comes; another address never shows the old one
  const same = url != null && st.url === url
  return { data: mine || same ? st.data : null, error: mine ? st.error : null, status: mine ? st.status : null, loading: url != null && !mine, reload: useCallback(() => setAgain((n) => n + 1), []) }
}

export interface Polled<T> { data: T | null; error: string | null; /** Reads failed too often in a row: the page stopped asking. */ stopped: boolean; again: () => void }

/** A GET read every `ms` until `over(answer)` is true. A failed read keeps the last answer and is tried again after a longer wait; five in a row stop it (`stopped`, with `error`). A 404 stops it at once. */
export function usePoll<T>(url: string | null, over: (d: T) => boolean, ms = 1500): Polled<T> {
  const [st, setSt] = useState<{ url: string; data: T | null; error: string | null; stopped: boolean }>({ url: '', data: null, error: null, stopped: false })
  const [kick, setKick] = useState(0)
  const overRef = useRef(over)
  overRef.current = over
  useEffect(() => {
    if (url == null) return
    let dead = false
    let timer: ReturnType<typeof setTimeout> | null = null
    let fails = 0
    const read = () => {
      getJson<T>(url)
        .then((d) => {
          if (dead) return
          fails = 0
          setSt({ url, data: d, error: null, stopped: false })
          if (!overRef.current(d)) timer = setTimeout(read, ms)
        })
        .catch((e: unknown) => {
          if (dead) return
          fails++
          const gone = e instanceof ApiError && e.status === 404
          if (gone || fails >= 5) {
            setSt((o) => ({ url, data: o.url === url ? o.data : null, error: gone ? errMsg(e) : `Could not follow it: ${errMsg(e)}`, stopped: true }))
            return
          }
          setSt((o) => ({ url, data: o.url === url ? o.data : null, error: `Could not refresh: ${errMsg(e)}`, stopped: false }))
          timer = setTimeout(read, ms * 2 ** Math.min(fails, 3))
        })
    }
    read()
    return () => { dead = true; if (timer) clearTimeout(timer) }
  }, [url, ms, kick])
  const mine = url != null && st.url === url
  return { data: mine ? st.data : null, error: mine ? st.error : null, stopped: mine && st.stopped, again: useCallback(() => setKick((n) => n + 1), []) }
}

export interface PostCheck<T> { answer: T | null; sig: string | null; error: string | null; busy: boolean; retry: () => void }

/** The check of a body, asked once the body has stood still for CHECK_MS. A null body is not sent; an answer to an older body is dropped. */
export function usePostCheck<B, T>(path: string, body: B | null): PostCheck<T> {
  const [again, setAgain] = useState(0)
  const [st, setSt] = useState<{ answer: T | null; sig: string | null; error: string | null }>({ answer: null, sig: null, error: null })
  const seq = useRef(0)
  const deb = useRef<Debounce<B> | null>(null)
  if (!deb.current) {
    deb.current = new Debounce<B>(CHECK_MS, (b) => {
      const n = ++seq.current
      const sig = JSON.stringify(b)
      sendJson<T>('POST', path, b)
        .then((a) => { if (seq.current === n) setSt({ answer: a, sig, error: null }) })
        .catch((e: unknown) => { if (seq.current === n) setSt({ answer: null, sig, error: errMsg(e) }) })
    })
  }
  const sig = body ? JSON.stringify(body) : null
  useEffect(() => {
    if (!body) {
      deb.current?.cancel()
      seq.current++
      return
    }
    deb.current?.push(body)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig, again])
  useEffect(() => () => { deb.current?.cancel(); seq.current++ }, [])
  const retry = useCallback(() => {
    setSt((o) => ({ ...o, sig: null, error: null }))
    setAgain((n) => n + 1)
  }, [])
  return { ...st, busy: sig != null && st.sig !== sig, retry }
}
