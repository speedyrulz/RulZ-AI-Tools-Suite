// The Queue page with a long list: a batch card out of sight is not laid out or painted. It counts with the height it will
// have, so the scroll bar is right from the start.
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, expect, it, vi } from 'vitest'
import type { Job } from '@shared/types'
import { TooltipProvider } from '@renderer/components/ui'
import { groupBatches } from '@renderer/lib/jobs'
import { QueuePage } from '@renderer/pages/QueuePage'
import { useJobs } from '@renderer/stores/jobs'
import { boot, teardown } from './helpers'

vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

afterEach(teardown)

const page = (): string => renderToString(createElement(TooltipProvider, null, createElement(QueuePage))).replaceAll('<!-- -->', '')
const cards = (html: string): string[] => html.match(/<section[^>]*content-visibility:auto[^>]*>/g) ?? []

it('every batch card is skipped while it is out of sight, with the height of its rows', async () => {
  await boot()
  const one = useJobs.getState().jobs[0]
  const batch = (id: string, n: number): Job[] => Array.from({ length: n }, (_, index) => ({ ...one, id: `${id}-${index}`, batchId: id, index }))
  useJobs.setState({ jobs: [...batch('a', 1), ...batch('b', 8), ...batch('c', 400)] })
  const html = page()
  expect(groupBatches(useJobs.getState().jobs).map((g) => g.jobs.length)).toEqual([400, 8, 1])
  // a card with n rows is 94 + 82 n px high, 42 of it padding and border
  expect(cards(html).map((c) => Number(/contain-intrinsic-height:auto (\d+)px/.exec(c)?.[1]))).toEqual([400, 8, 1].map((n) => 52 + 82 * n))
  expect(html.match(/<li /g)).toHaveLength(409) // all of them are on the page
})

it('an empty list has no such card', async () => {
  await boot()
  useJobs.setState({ jobs: [] })
  const html = page()
  expect(cards(html)).toEqual([])
  expect(html).toContain('No jobs')
})
