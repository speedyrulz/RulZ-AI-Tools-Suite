// Two questions to a Python environment: what is installed (quick, nothing is loaded) and whether it works with the card.
import { pythonEnv } from '../engine/env'
import { isRecord } from '../files'
import type { Run, RunResult } from './run'

const MARK = '@rulz '

const INSPECT = `
import ast, importlib.metadata as m, json, sys
def version(name):
    try:
        return m.version(name)
    except m.PackageNotFoundError:
        return None
cuda = None
if version("torch"):
    for node in ast.parse(m.distribution("torch").locate_file("torch/version.py").read_text(encoding="utf-8")).body:
        for target in getattr(node, "targets", None) or [getattr(node, "target", None)]:
            if getattr(target, "id", None) == "cuda":
                cuda = ast.literal_eval(node.value)
names = ("torch", "av", "opencv-python", "opencv-python-headless", "triton-windows", "wgpkernels")
print("${MARK}" + json.dumps({"python": sys.version.split()[0], "prefix": sys.prefix, "cuda": cuda, "packages": {n: version(n) for n in names}}))
`

const TRY = `
import json, sys
import av, cv2, torch
answer = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda, "device": None, "problem": None}
try:
    if torch.cuda.is_available():
        x = torch.ones((2, 2), device="cuda:0")
        assert float((x @ x).sum()) == 8
        answer["device"] = torch.cuda.get_device_name(0)
except Exception as e:
    answer["problem"] = f"{type(e).__name__}: {e}"
print("${MARK}" + json.dumps(answer))
`

export interface Inspected {
  python: string
  prefix: string
  cuda: string | null
  packages: Record<string, string | null>
}

export interface Tried {
  python: string
  torch: string
  cuda: string | null
  /** The card PyTorch works with; null when it sees none. */
  device: string | null
  problem: string | null
}

export type Asked<T> = { value: T; result: RunResult } | { value: null; result: RunResult }

async function ask<T>(run: Run, python: string, script: string, vars: Record<string, string>, timeoutMs: number, cwd: string, signal?: AbortSignal, onLine?: (line: string) => void): Promise<Asked<T>> {
  const result = await run(python, ['-I', '-B', '-X', 'utf8', '-c', script], { cwd, env: pythonEnv(vars), timeoutMs, signal, onLine: onLine && ((l) => l.startsWith(MARK) || onLine(l)) })
  const line = result.stdout.split('\n').findLast((l) => l.startsWith(MARK))
  try {
    const value: unknown = line ? JSON.parse(line.slice(MARK.length)) : null
    if (result.code === 0 && isRecord(value)) return { value: value as T, result }
  } catch {
    /* no answer */
  }
  return { value: null, result }
}

export const inspectPython = (run: Run, python: string, cwd: string): Promise<Asked<Inspected>> => ask(run, python, INSPECT, {}, 60_000, cwd)

/** Loads PyTorch, so it takes some seconds, and much longer the first time. `vars`: which card. */
export const tryPython = (run: Run, python: string, cwd: string, vars: Record<string, string>, signal?: AbortSignal, onLine?: (line: string) => void): Promise<Asked<Tried>> =>
  ask(run, python, TRY, vars, 10 * 60_000, cwd, signal, onLine)
