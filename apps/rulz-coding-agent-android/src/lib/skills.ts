import type { ReSkillsStatus } from '@shared/types'

/** Shown where the Skills switch would be when the computer runs a RulZ Coding Agent older than 0.26.0. */
export const SKILLS_OLD_MSG = 'Update RulZ Coding Agent on the computer to 0.26.0 or later to use skills.'

/** The Skills switch's hint for practice tasks and batch runs. */
export const SKILLS_HINT = 'Offer the model the RE skills from RulZ LLM Suite. Off keeps practice results comparable with earlier runs.'

/**
 * What the Skills switch shows, from the computer's overview: hidden (an older computer app),
 * disabled with the reason (skills not available), or enabled.
 */
export type SkillsAccess = { state: 'hidden' } | { state: 'disabled'; reason: string } | { state: 'enabled' }

export function skillsAccess(skills: ReSkillsStatus | undefined): SkillsAccess {
  if (!skills) return { state: 'hidden' }
  if (!skills.available) return { state: 'disabled', reason: skills.reason || 'Skills are not available on the computer.' }
  return { state: 'enabled' }
}

/** Whether a request may offer skills: only when the switch is on and enabled. */
export function skillsWanted(on: boolean, access: SkillsAccess): boolean {
  return on && access.state === 'enabled'
}
