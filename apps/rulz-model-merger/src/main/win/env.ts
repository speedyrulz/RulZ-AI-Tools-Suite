// The environment every Python child of the app gets on Windows (its own ComfyUI, scripts, the winhost and Ctrl+C
// helpers): UTF-8 everywhere, unbuffered output, no .pyc files written next to the scripts, pip never reaching the
// network, and CUDA numbering the cards in PCI bus order (the order nvidia-smi uses, so --cuda-device N is card N).

export const PYTHON_BASE_ENV: Readonly<Record<string, string>> = Object.freeze({
  PYTHONUTF8: '1',
  PYTHONIOENCODING: 'utf-8',
  PYTHONUNBUFFERED: '1',
  PYTHONDONTWRITEBYTECODE: '1',
  PIP_NO_INDEX: '1',
  CUDA_DEVICE_ORDER: 'PCI_BUS_ID'
})

/**
 * `base` (default: this process's environment) plus PYTHON_BASE_ENV plus `extra`. Keys are matched without regard to
 * case, as Windows does, so an inherited `Path` and an `extra` `PATH` never both end up in the result. A value of
 * `undefined` in `extra` removes that variable.
 */
export function pythonEnv(extra: Record<string, string | undefined> = {}, base: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...base }
  const set = (key: string, value: string | undefined): void => {
    for (const k of Object.keys(env)) if (k.toLowerCase() === key.toLowerCase()) delete env[k]
    if (value !== undefined) env[key] = value
  }
  // A leftover of a venv launcher would point the interpreter at another venv.
  set('__PYVENV_LAUNCHER__', undefined)
  for (const [k, v] of Object.entries(PYTHON_BASE_ENV)) set(k, v)
  for (const [k, v] of Object.entries(extra)) set(k, v)
  return env
}
