import { SKILLS_HINT, SKILLS_OLD_MSG, type SkillsAccess } from '../lib/skills'
import { Switch } from './ui'

/** The Skills switch for practice tasks and batch runs: a muted line, a disabled switch, or the switch, by what the computer reports. */
export function SkillsSwitch({ access, checked, onCheckedChange }: { access: SkillsAccess; checked: boolean; onCheckedChange: (v: boolean) => void }) {
  if (access.state === 'hidden') return <p className="text-[13px] text-muted">{SKILLS_OLD_MSG}</p>
  const disabled = access.state === 'disabled'
  return (
    <label className="flex items-center justify-between gap-3 text-[14px]">
      <span className="min-w-0">
        <span className="block">Skills</span>
        <span className="block text-[12px] text-muted">{disabled ? access.reason : SKILLS_HINT}</span>
      </span>
      <Switch checked={checked && !disabled} disabled={disabled} onCheckedChange={onCheckedChange} label="Skills" />
    </label>
  )
}
