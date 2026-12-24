import { toast } from 'sonner'
import { create } from 'zustand'
import { pathTo, type AdventureNode } from '@shared/adventure'
import { loadPref, savePref } from '../lib/native'
import { appendSections, NO_VOICE_MESSAGE, startSession, useSpeech, type ReadingSection, type StartResult } from '../lib/speech'
import { useAdventure } from './adventure'

// Reading adventure passages aloud: the speaker button, and the switch to read new ones by itself.

export const AUTO_READ_PREF = 'adventureAutoRead'

/** The switch is this phone's, for all adventures, and off until switched on. */
export const useAutoRead = create<{ on: boolean, load: () => Promise<void>, set: (on: boolean) => void }>((set) => {
  let changed = false
  return {
    on: false,
    load: async () => {
      changed = false
      const stored = await loadPref<unknown>(AUTO_READ_PREF, false)
      // A tap made while the phone was still reading wins.
      if (!changed) set({ on: stored === true })
    },
    set: (on) => {
      changed = true
      set({ on })
      void savePref(AUTO_READ_PREF, on).then((kept) => {
        if (!kept) toast.error('The phone could not keep this setting.')
      })
    }
  }
})

const readingKey = (adventureId: string): string => `adventure:${adventureId}`
/** The passage only: choices are not read. */
const sectionOf = (node: AdventureNode, number: number): ReadingSection => ({ id: node.id, label: `Passage ${number}`, text: node.text, kind: 'adventure' })

function told(result: StartResult): void {
  if (result === 'no-voice') toast.error(NO_VOICE_MESSAGE)
  if (result === 'nothing') toast.info('This passage has no text to read.')
}

/** The speaker button: reads this passage now. */
export async function readPassage(adventureId: string, node: AdventureNode, number: number): Promise<void> {
  told(await startSession([sectionOf(node, number)], { key: readingKey(adventureId) }))
}

/**
 * Reads the new passage this phone started, once: after the reading in progress, or now. Looked at when the adventure
 * changes; while the passage itself has not arrived it waits.
 */
export function readIfNew(): void {
  const { adventure, position, toRead } = useAdventure.getState()
  const node = toRead ? adventure?.nodes[toRead] : undefined
  if (!adventure || !node) return
  useAdventure.setState({ toRead: null })
  if (!useAutoRead.getState().on || position !== node.id) return
  const number = pathTo(adventure, node.id).length
  const path = pathTo(adventure, node.id)
  const { status, section, sectionIds } = useSpeech.getState()
  // Queued only behind passages of this same story line that are being read. A paused reading (after a look at another
  // app, say) would never get to it, and what was left behind by Try again or another path is not worth finishing.
  const wanted = (status === 'playing' || status === 'loading') && sectionIds.slice(section?.index ?? 0).every((id) => path.some((p) => p.id === id))
  if (!wanted || !appendSections(readingKey(adventure.id), [sectionOf(node, number)])) void readPassage(adventure.id, node, number)
}
