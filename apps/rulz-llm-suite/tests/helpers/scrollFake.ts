/// <reference lib="dom" />
// Stands in for IntersectionObserver, which the node environment does not have: a test says when what is watched comes near.
import { vi } from 'vitest'

export function fakeScroll(): { watched: () => number; near: () => void } {
  const all = new Set<{ tell: (near: boolean) => void }>()
  class Fake {
    constructor(private readonly told: (entries: { isIntersecting: boolean }[]) => void) {}
    observe(): void {
      all.add(this)
    }
    disconnect(): void {
      all.delete(this)
    }
    tell(near: boolean): void {
      this.told([{ isIntersecting: near }])
    }
  }
  vi.stubGlobal('IntersectionObserver', Fake)
  return { watched: () => all.size, near: () => [...all].forEach((o) => o.tell(true)) }
}
