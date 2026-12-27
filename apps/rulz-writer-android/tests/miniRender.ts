import React from 'react'

// Clicks through a component without a browser (the tests run in plain node): calls it as a function with its own
// hooks, keeps their state between renders, and gives the elements it returned, with their props, to look at and call.

type Props = Record<string, unknown>
export interface Shown {
  type: unknown
  props: Props
}

const internals = (React as unknown as { __CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE: { H: unknown } }).__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE

/** Calls a component's effects never; its state, refs, memos and stores work. `inside`: the components to go into (or their names). */
export function mini(component: (props: never) => unknown, props: Props, inside: unknown[] = []) {
  const cells = new Map<string, unknown[]>()
  const call = (fn: (p: never) => unknown, p: Props, path: string): unknown => {
    const own = cells.get(path) ?? []
    cells.set(path, own)
    let at = 0
    const cell = <T>(first: () => T): { value: T } => ((own[at] ??= { value: first() }), own[at++] as { value: T })
    const useState = <T>(first: T | (() => T)) => {
      const c = cell(() => (typeof first === 'function' ? (first as () => T)() : first))
      return [c.value, (next: T | ((now: T) => T)) => void (c.value = typeof next === 'function' ? (next as (now: T) => T)(c.value) : next)]
    }
    const before = internals.H
    internals.H = {
      useState,
      useRef: (first: unknown) => cell(() => ({ current: first })).value,
      useMemo: (make: () => unknown) => make(),
      useCallback: (f: unknown) => f,
      useEffect: () => undefined,
      useLayoutEffect: () => undefined,
      useDebugValue: () => undefined,
      useSyncExternalStore: (_subscribe: unknown, snapshot: () => unknown) => snapshot()
    }
    try {
      return fn(p as never)
    } finally {
      internals.H = before
    }
  }
  const all = (): Shown[] => {
    const out: Shown[] = []
    const walk = (node: unknown, path: string): void => {
      if (Array.isArray(node)) return node.forEach((n, i) => walk(n, `${path}.${i}`))
      if (!React.isValidElement(node)) return
      const el = node as unknown as Shown
      out.push(el)
      if (inside.includes(el.type) || (typeof el.type === 'function' && inside.includes(el.type.name))) walk(call(el.type as never, el.props, path), `${path}>`)
      else for (const [name, value] of Object.entries(el.props)) if (typeof value === 'object') walk(value, `${path}/${name}`)
    }
    walk(call(component, props, 'root'), 'root>')
    return out
  }
  const text = (node: unknown): string => (Array.isArray(node) ? node.map(text).join('') : React.isValidElement(node) ? text((node.props as Props).children) : typeof node === 'string' ? node.trim() : '')
  const find = (which: (el: Shown) => boolean): Shown => {
    const el = all().find(which)
    if (!el) throw new Error('Not on screen')
    return el
  }
  return {
    all,
    find,
    has: (which: (el: Shown) => boolean) => all().some(which),
    press: (label: string) => (find((el) => typeof el.props.onClick === 'function' && text(el.props.children) === label).props.onClick as () => void)(),
    type: (which: (el: Shown) => boolean, value: string) => (find((el) => typeof el.props.onChange === 'function' && which(el)).props.onChange as (e: unknown) => void)({ target: { value } })
  }
}
