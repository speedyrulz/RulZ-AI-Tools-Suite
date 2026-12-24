import { afterEach, describe, expect, it, vi } from 'vitest'

const h = vi.hoisted(() => ({ stops: 0 }))
vi.mock('../src/lib/speech', async (original) => ({
  ...(await original<typeof import('../src/lib/speech')>()),
  stopReading: () => void h.stops++
}))

import { watchReadingContext } from '../src/components/ReadAloud'
import { useSpeech } from '../src/lib/speech'
import { useLink } from '../src/stores/link'
import { useProject } from '../src/stores/project'
import { useUi } from '../src/stores/ui'

const project = (folder: string, id: string) => ({ folder, project: { id, title: 'T' } }) as never
const playing = (kind: 'scene' | 'chapter' | 'adventure') => useSpeech.setState({ reading: true, kind, section: { id: 's', label: 'L', kind, index: 0 } })

describe('what else ends a reading', () => {
  watchReadingContext()
  afterEach(() => {
    useSpeech.setState({ reading: false, section: null })
    useProject.setState({ state: null })
    useUi.setState({ sceneId: null })
    h.stops = 0
  })

  it('another project, or closing it, stops; the same project read again does not', () => {
    useProject.setState({ state: project('F', 'p1') })
    playing('chapter')
    useProject.setState({ state: project('F', 'p1') })
    expect(h.stops).toBe(0)
    useProject.setState({ state: project('F', 'p2') })
    expect(h.stops).toBe(1)
    useProject.setState({ state: null })
    expect(h.stops).toBe(2)
  })

  it('leaves an adventure reading alone when a project goes', () => {
    useProject.setState({ state: project('F', 'p1') })
    playing('adventure')
    useProject.setState({ state: null })
    expect(h.stops).toBe(0)
  })

  it('another computer stops', () => {
    playing('adventure')
    useLink.setState({ currentId: 'other' })
    expect(h.stops).toBe(1)
  })

  it('also while the voice is still being found, before there is a section', () => {
    useUi.setState({ sceneId: 's1' })
    useSpeech.setState({ reading: false, kind: 'scene', section: null })
    useUi.setState({ sceneId: 's2' })
    expect(h.stops).toBe(1)
    useSpeech.setState({ kind: null })
  })

  it('another scene stops a scene reading only', () => {
    useUi.setState({ sceneId: 's1' })
    playing('chapter')
    useUi.setState({ sceneId: 's2' })
    expect(h.stops).toBe(0)
    playing('scene')
    useUi.setState({ sceneId: 's3' })
    expect(h.stops).toBe(1)
  })
})
