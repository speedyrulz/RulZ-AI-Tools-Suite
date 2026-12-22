// @vitest-environment happy-dom
// An instance card's menu, opened (4.142.0): every entry of gpusModel.instanceMenu is drawn. Until then the two
// entries that start a group ("Favorite this machine", "Remove from the Fleet") were drawn as their dividing line
// alone, so an instance could not be taken out of the Fleet from the new UI at all.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { InstanceCard } from './GpusInstances'
import { instanceMenu } from './gpusModel'
import type { MenuId, VastInstance } from './gpusModel'
import { menuRows } from './ui'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const inst = (over: Partial<VastInstance> = {}): VastInstance => ({
  id: 4242, label: 'rig', status: 'running', gpu_name: 'RTX 5090', num_gpus: 1, dph_total: 0.45, per_hour: 0.45, billing: true, ours: true, machine_id: 777, up: true, stopped: false,
  on_account: true, in_fleet: true, mark: '', stopping: false, send: null, update_job: null,
  fleet: { state: 'idle', accept: true, error: null, age: 5, run: null, trainer: { version: '4.100.0', commit: 'abc' }, newer: null, updating: false, update: null, disk_free_gb: 120, disk_total_gb: 300 },
  actions: { stop: true, start: false, destroy: true, reboot: true, update: true, remove_from_fleet: true, favorite: true, ignore: true },
  local_only: ['start', 'destroy'], ...over
})
const gone = () => inst({ on_account: false, left_account: true, up: false, status: 'not on the account', machine_id: null, fleet: { ...inst().fleet!, state: 'gone' }, actions: { ...inst().actions, stop: false, destroy: false, favorite: false, ignore: false } })

describe('the rows a menu draws', () => {
  it('keeps an item that also starts a group: a line, then the item', () => {
    const rows = menuRows([{ label: 'A' }, { label: 'B', sep: true, note: 'why' }, { sep: true, label: '' }, { label: 'C' }])
    expect(rows.map((r) => (r.sep ? '-' : r.label))).toEqual(['A', '-', 'B', '-', 'C'])
    expect(rows[2]).toMatchObject({ label: 'B', note: 'why', sep: false })
  })
})

describe('an instance card with its menu open', () => {
  let host: HTMLDivElement
  let root: Root
  let picked: [MenuId, number][]
  beforeEach(() => {
    host = document.createElement('div')
    document.body.appendChild(host)
    root = createRoot(host)
    picked = []
  })
  afterEach(() => {
    act(() => root.unmount())
    host.remove()
  })
  const open = (i: VastInstance) => {
    act(() => root.render(createElement(InstanceCard, { inst: i, topic: null, local: true, render: null, onPick: (id: MenuId, x: VastInstance) => { picked.push([id, x.id]) } })))
    act(() => (host.querySelector('button[aria-label="Actions for instance 4242"]') as HTMLButtonElement).click())
    return [...host.querySelectorAll('[role="menuitem"]')] as HTMLElement[]
  }
  const names = (items: HTMLElement[]) => items.map((m) => m.querySelector('span')!.childNodes[0].textContent)

  it('draws every entry of the menu, the two that start a group included', () => {
    const items = open(inst())
    expect(names(items)).toEqual(instanceMenu(inst(), true, null).map((m) => m.label))
    expect(names(items)).toContain('Favorite this machine')
    expect(names(items)).toContain('Remove from the Fleet')
    expect(host.querySelectorAll('[role="separator"]').length).toBe(2)
  })

  it('takes an instance that left the account off the list, from the menu and from the button on the card', () => {
    const items = open(gone())
    const entry = items.find((m) => m.textContent === 'Remove from this list')!
    expect(entry.getAttribute('aria-disabled')).toBeNull()
    act(() => entry.click())
    expect(picked).toEqual([['fleet_remove', 4242]])
    const button = [...host.querySelectorAll('[data-testid="inst-left-4242"] button')][0] as HTMLButtonElement
    expect(button.textContent).toBe('Remove from this list')
    act(() => button.click())
    expect(picked).toEqual([['fleet_remove', 4242], ['fleet_remove', 4242]])
  })
})
