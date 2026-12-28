import { create } from 'zustand'
import type { AdventureSetup, AdventureStarter } from '@shared/adventure'
import { currentComputer } from './link'

// The New adventure form, kept in memory until the adventure is created: leaving the page must not lose what was typed.

interface NewAdventure {
  setup: AdventureSetup
  fromProject: boolean
  folder: string
  /** The starter idea chosen last: its texts were not typed by the person. */
  starter: AdventureStarter | null
  /** The computer is creating it. Kept here, so the page opened again can't create it a second time. */
  busy: boolean
}

const EMPTY: NewAdventure = {
  setup: { title: '', genre: '', premise: '', character: '', tone: '', length: 'medium', choiceCount: 3, modelId: null, temperature: null },
  fromProject: false,
  folder: '',
  starter: null,
  busy: false
}

/** The form belongs to one computer (its models and projects): on another one the page starts empty. */
export const useNewAdventure = create<{ computer: string | undefined; form: NewAdventure }>(() => ({ computer: undefined, form: EMPTY }))

const here = (): string | undefined => currentComputer()?.id

export const formHere = (s: { computer: string | undefined; form: NewAdventure }): NewAdventure => (s.computer === here() ? s.form : EMPTY)

export function changeNewAdventure(patch: Partial<NewAdventure>): void {
  useNewAdventure.setState((s) => ({ computer: here(), form: { ...formHere(s), ...patch } }))
}

/** Marks the form as being created. Call the result when the computer answered: a created form is emptied, unless it was changed meanwhile. */
export function sendNewAdventure(): (created: boolean) => void {
  const computer = here()
  const sent = formHere(useNewAdventure.getState()).setup
  changeNewAdventure({ busy: true })
  return (created) =>
    useNewAdventure.setState((s) => (s.computer !== computer ? s : { computer, form: created && s.form.setup === sent ? EMPTY : { ...s.form, busy: false } }))
}

const STARTER_FIELDS = ['title', 'genre', 'premise', 'character', 'tone'] as const

/** Would a starter idea replace text the person typed? */
export const typedOver = ({ setup, starter }: NewAdventure): boolean => STARTER_FIELDS.some((k) => !!setup[k].trim() && setup[k] !== starter?.[k])

export function takeStarter(starter: AdventureStarter): void {
  const { setup } = formHere(useNewAdventure.getState())
  changeNewAdventure({ starter, setup: { ...setup, title: starter.title, genre: starter.genre, premise: starter.premise, character: starter.character, tone: starter.tone } })
}
