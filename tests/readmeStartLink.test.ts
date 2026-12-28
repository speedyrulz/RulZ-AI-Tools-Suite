// A link to a section further down (the "details" links in the first table of RulZ AI Trainer's README) that is clicked while
// only the beginning of a long README is there: the page goes to that section as soon as it has come.
import { createElement, type ComponentType } from 'react'
import type { Root } from 'hast'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { tinyPage, TinyElement } from './tinyPage'

/** (a name the type check does not follow: this file is checked without the browser's types) */
const load = (file: string): Promise<Record<string, any>> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)

let page: Awaited<ReturnType<typeof tinyPage>>
let undraw: () => Promise<void>
let came: { start: (tree: Root) => void; whole: (tree: Root) => void }
let went: string[]

const el = (tagName: string, properties: Record<string, string>, value: string): Root['children'][number] => ({ type: 'element', tagName, properties, children: [{ type: 'text', value }] })
const START: Root = { type: 'root', children: [el('h2', { id: 'here' }, 'Here'), el('a', { href: '#krea-2' }, 'details'), el('a', { href: '#z-%C3%A9' }, 'more'), el('a', { href: '#here' }, 'up'), el('a', { href: '#nowhere' }, 'broken')] }
const WHOLE: Root = { type: 'root', children: [...START.children, el('h2', { id: 'krea-2' }, 'Krea 2'), el('h2', { id: 'z-é' }, 'Z')] }
const click = (text: string): Promise<void> => page.act(() => page.body.all('a').find((a) => a.textContent === text)!.handle('onClick'))

beforeEach(async () => {
  vi.resetModules()
  vi.doMock('../src/renderer/src/lib/api', () => ({ invoke: async () => ({ markdown: '', assetBase: '', linkBase: '', source: 'bundled' }) }))
  vi.doMock('../src/renderer/src/stores/apps', () => ({ openLink: () => undefined }))
  vi.doMock('../src/renderer/src/lib/readmeTrees', () => ({ readmeTree: (_id: string, _doc: unknown, start: (tree: Root) => void) => new Promise<Root>((whole) => (came = { start, whole })) }))
  vi.stubGlobal('CSS', { escape: (s: string) => s })
  went = []
  vi.spyOn(TinyElement.prototype, 'querySelector').mockImplementation(function (this: TinyElement, s: string) {
    const section = this.all('h2').find((h) => s === `.md [id="${h.attributes.id}"]`)
    return section ? Object.assign(section, { closest: () => null }) : null
  })
  vi.spyOn(TinyElement.prototype, 'scrollIntoView').mockImplementation(function (this: TinyElement) {
    went.push(this.attributes.id)
  })
  page = await tinyPage({})
  undraw = await page.draw(createElement((await load('components/Readme')).Readme as ComponentType<{ appId: string }>, { appId: 'rulz-trainer' }))
  await page.act(() => came.start(START))
})
afterEach(async () => {
  await undraw()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  for (const file of ['lib/api', 'stores/apps', 'lib/readmeTrees']) vi.doUnmock(`../src/renderer/src/${file}`)
})

it('goes to the section when it has come, once', async () => {
  await click('details')
  expect(went).toEqual([])
  await page.act(() => came.whole(WHOLE))
  expect(went).toEqual(['krea-2'])
  await click('up')
  await click('more')
  expect(went).toEqual(['krea-2', 'here', 'z-é'])
})

it('goes to the section of the last link that was clicked', async () => {
  await click('details')
  await click('more')
  await page.act(() => came.whole(WHOLE))
  expect(went).toEqual(['z-é'])
})

it('stays where it is after a link to a section that was there, a link to none, or no click', async () => {
  await click('details')
  await click('up')
  expect(went).toEqual(['here'])
  await page.act(() => came.whole(WHOLE))
  await click('broken')
  expect(went).toEqual(['here'])
})
