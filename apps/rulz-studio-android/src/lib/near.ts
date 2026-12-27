/**
 * Calls `onNear` when `el` comes within `margin` pixels of what is on screen. The pages scroll inside a container of their
 * own, and an observer's margin only widens its root: with the window as the root, the container's edge still cuts the
 * element off and nothing is loaded ahead. Returns the function that stops watching.
 */
export function watchNear(el: Element, margin: number, onNear: () => void): () => void {
  const io = new IntersectionObserver((entries) => entries.some((e) => e.isIntersecting) && onNear(), { root: el.closest('.overflow-y-auto'), rootMargin: `${margin}px` })
  io.observe(el)
  return () => io.disconnect()
}
