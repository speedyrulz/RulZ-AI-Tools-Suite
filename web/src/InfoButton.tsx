// The (i) beside a setting: opens that setting's full text in the Help panel.
import * as I from './icons'
import { openSetting } from './helpStore'

export function InfoButton({ settingKey, label }: { settingKey: string; label: string }) {
  return (
    <button type="button" className="rz-iconbtn rz-iconbtn--sm hp-info" aria-label={`About ${label}`} title="About this setting" onClick={() => openSetting(settingKey)}>
      <I.Info className="rz-icon" aria-hidden />
    </button>
  )
}
