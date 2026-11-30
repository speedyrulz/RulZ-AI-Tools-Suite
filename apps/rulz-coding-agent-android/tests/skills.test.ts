import { describe, expect, it } from 'vitest'
import { skillsAccess, skillsWanted } from '../src/lib/skills'

describe('Skills switch access', () => {
  it('is hidden when the computer app is older than 0.26.0 (no skills in the overview)', () => {
    expect(skillsAccess(undefined)).toEqual({ state: 'hidden' })
    expect(skillsWanted(true, skillsAccess(undefined))).toBe(false)
  })

  it('is disabled with the computer reason when skills are not available', () => {
    expect(skillsAccess({ available: false, count: 0, offer: false, reason: 'RulZ LLM Suite is older than 0.44.0' })).toEqual({
      state: 'disabled',
      reason: 'RulZ LLM Suite is older than 0.44.0'
    })
    expect(skillsAccess({ available: false, count: 0, offer: false })).toEqual({ state: 'disabled', reason: 'Skills are not available on the computer.' })
    expect(skillsWanted(true, skillsAccess({ available: false, count: 0, offer: false }))).toBe(false)
  })

  it('is enabled when skills are available, and only offered when the switch is on', () => {
    const access = skillsAccess({ available: true, count: 22, offer: false })
    expect(access).toEqual({ state: 'enabled' })
    expect(skillsWanted(true, access)).toBe(true)
    expect(skillsWanted(false, access)).toBe(false)
  })
})
