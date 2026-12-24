import { PYTHON_TIMEOUT_MAX, PYTHON_TIMEOUT_MIN, type PythonToolSettings } from '@shared/python'
import { useApp } from '../../stores/app'
import { Field, NumberInput, Switch } from '../ui'

/** Settings for the built-in run_python tool (0.78.0). */
export function PythonToolSection() {
  const settings = useApp((s) => s.settings)
  const update = useApp((s) => s.updateSettings)
  if (!settings) return null
  const python = settings.python
  const set = (patch: Partial<PythonToolSettings>): void => void update({ python: { ...python, ...patch } })
  return (
    <>
      <Field
        inline
        label="Let models run Python"
        hint="Adds run_python to the chat's tools (Let the model use tools must be on too). The code runs in a sandbox: standard library only, no files of this PC, no programs, no internet. Each call asks first unless you allowed the tool."
      >
        <Switch checked={python.enabled} onCheckedChange={(v) => set({ enabled: v })} />
      </Field>
      {python.enabled && (
        <Field label="Time limit (seconds)" hint={`A run that takes longer is stopped. ${PYTHON_TIMEOUT_MIN} to ${PYTHON_TIMEOUT_MAX}.`}>
          {/* An emptied field keeps the old limit. */}
          <NumberInput
            className="h-8.5 w-full text-left"
            min={PYTHON_TIMEOUT_MIN}
            max={PYTHON_TIMEOUT_MAX}
            value={python.timeoutSeconds}
            onChange={(v) => v !== null && set({ timeoutSeconds: Math.round(v) })}
          />
        </Field>
      )}
    </>
  )
}
