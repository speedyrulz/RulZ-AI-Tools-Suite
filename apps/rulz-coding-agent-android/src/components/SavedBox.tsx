import { useEffect, useRef, useState, type ReactNode } from 'react'

/**
 * A box saved when it is left. It is filled again when the value changes on the computer, but not while the owner is
 * in it, nor when what they typed could not be saved. `children` gets the value it was filled with and `leave`, for
 * the value it is left with: only one that differs from what was filled in or last sent was edited here, so an old
 * value is never written back over a newer one.
 */
export function SavedBox<T extends string | number>({ saved, save, children }: { saved: T; save: (v: T) => Promise<boolean>; children: (filled: T, leave: (v: T) => void) => ReactNode }) {
  const [filled, setFilled] = useState(saved)
  const box = useRef<HTMLDivElement>(null)
  const last = useRef(saved)
  const fill = (): void => {
    last.current = saved
    setFilled(saved)
  }
  useEffect(() => {
    if (!box.current?.contains(document.activeElement)) fill()
  }, [saved])
  const leave = (v: T): void => {
    if (v === last.current) return fill()
    const before = last.current
    last.current = v
    void save(v).then((ok) => {
      // Not saved: the text stays, and leaving the box again tries once more.
      if (!ok && last.current === v) last.current = before
    })
  }
  return (
    <div ref={box} key={filled} className="contents">
      {children(filled, leave)}
    </div>
  )
}
