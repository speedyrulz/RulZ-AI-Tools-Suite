// The (i) beside a setting: opens that setting's full text in the Help panel. Where the page does not print the setting's
// short hint (the folding cards of All settings), the hint is this button's tooltip.
import * as I from './icons'
import { openSetting } from './helpStore'

export function InfoButton({ settingKey, label, hint }: { settingKey: string; label: string; hint?: string }) {
  return (
    <button type="button" className="rz-iconbtn rz-iconbtn--sm hp-info" aria-label={`About ${label}`} title={hint || 'About this setting'} onClick={() => openSetting(settingKey)}>
      <I.Info className="rz-icon" aria-hidden />
    </button>
  )
}
