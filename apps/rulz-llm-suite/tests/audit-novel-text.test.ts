// Regression tests for text read from the model and from hand-written files: Adventure choices and bible front matter.
import { describe, expect, it } from 'vitest'
import { applyStateChanges, diffState } from '@shared/adventure'
import { parseChoosing } from '@shared/adventurePrompts'
import { formatEntry, parseEntry } from '@shared/frontMatter'

const choices = (list: string[]): string[] => {
  const r = parseChoosing(JSON.stringify({ choices: list, ended: false, changes: {} }), 4)
  return r.ok ? r.value.choices : []
}

describe('Adventure choices', () => {
  it('keeps the quotes of speech inside a choice', () => {
    expect(choices(['Shout "Stop!"', '"Who are you?" you ask the ferryman', 'Whisper “not yet”'])).toEqual(['Shout "Stop!"', '"Who are you?" you ask the ferryman', 'Whisper “not yet”'])
  })
  it('keeps a choice that is speech at both ends, emphasis inside it and apostrophes', () => {
    const list = ['"Halt," you say, "or else"', 'Tell her *no*', "'Tis late, go home", "Follow the dogs'"]
    expect(choices(list)).toEqual(list)
  })
  it('still removes quotes and marks around the whole choice', () => {
    expect(choices(['"Open the door"', '**Run away**', '“Hide”', "'Don't look'"])).toEqual(['Open the door', 'Run away', 'Hide', "Don't look"])
    expect(choices(['**"Wait for Oskar\'s boat"**', '"Climb', '***', '"_Swim_"'])).toEqual(["Wait for Oskar's boat", 'Climb', 'Swim'])
  })
})

describe('Adventure state edits', () => {
  it('keeps a hand edit that only changes the capitals of an item, a fact or a stat', () => {
    const from = { inventory: ['rusty key', 'rope'], stats: { health: 8 }, flags: ['met wren'] }
    const to = { inventory: ['Rusty Key', 'rope'], stats: { Health: 8 }, flags: ['Met Wren'] }
    const got = applyStateChanges(from, diffState(from, to))
    expect([...got.inventory].sort()).toEqual([...to.inventory].sort())
    expect(got.flags).toEqual(to.flags)
    expect(got.stats).toEqual(to.stats)
    expect(diffState(to, to)).toEqual({ addItems: [], removeItems: [], setStats: [], removeStats: [], addFlags: [], removeFlags: [] })
  })
})

describe('bible front matter written by hand', () => {
  it('keeps names, aliases and triggers that look like numbers or booleans as they were written', () => {
    const e = parseEntry('bond', '---\nname: 007\nkind: character\naliases: [Yes, 1.10]\ntriggers:\n  - 0042\n---\nAn agent.\n')
    expect(e.name).toBe('007')
    expect(e.aliases).toEqual(['Yes', '1.10'])
    expect(e.triggers).toEqual(['0042'])
    const back = parseEntry('bond', formatEntry(e))
    expect([back.name, back.aliases, back.triggers]).toEqual(['007', ['Yes', '1.10'], ['0042']])
  })
})
