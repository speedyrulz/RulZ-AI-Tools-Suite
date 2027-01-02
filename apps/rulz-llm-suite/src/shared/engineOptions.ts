// Which extra arguments decide what the engine options (automatic MoE GPU cache, repeated-text speed-up) would. Shared so that
// the load form can say "the extra argument wins" with the same rule the load uses.

/**
 * Splits a command-line string into arguments, honouring double quotes around a whole argument or around the value of
 * --flag="...". Quotes anywhere else are text: JSON typed without quotes around it must keep its own.
 */
export function splitArgs(input: string): string[] {
  const out: string[] = []
  const re = /(-[^\s"=]*=)?"((?:[^"\\]|\\.)*)"(?!\S)|"((?:[^"\\]|\\.)*)"|(\S+)/g
  let m: RegExpExecArray | null
  while ((m = re.exec(input))) {
    const quoted = m[2] ?? m[3]
    out.push(quoted !== undefined ? (m[1] ?? '') + quoted.replace(/\\"/g, '"') : m[4])
  }
  return out
}

/** The flags the extra arguments set, normalised the way llama.cpp reads them (--x_y is --x-y, --x=y is --x). */
function extraFlags(extraArgs: string): string[] {
  const out: string[] = []
  for (const token of splitArgs(extraArgs)) {
    if (!token.startsWith('-')) continue
    const name = token.split('=')[0]
    out.push(name.startsWith('--') ? name.replace(/_/g, '-') : name)
  }
  return out
}

const MOE_EXTRA_FLAGS = new Set(['--cpu-moe', '-cmoe', '--n-cpu-moe', '-ncmoe'])

/** The extra argument that says where the experts go (so the automatic cache would fight it), or null. */
export function moeCacheExtraArg(extraArgs: string): string | null {
  return extraFlags(extraArgs).find((f) => MOE_EXTRA_FLAGS.has(f) || f.startsWith('--moe-cache')) ?? null
}

const DECENSOR_EXTRA_FLAGS = new Set(['--decensor', '--auto-decensor', '--decensor-strength', '--control-vector', '--control-vector-scaled'])

/** The extra argument that sets the decensor already, or a control vector (which makes llama-server skip it), or null. */
export function decensorExtraArg(extraArgs: string): string | null {
  return extraFlags(extraArgs).find((f) => DECENSOR_EXTRA_FLAGS.has(f)) ?? null
}

/** The extra argument that sets --spec-type already, or null. */
export function specTypeExtraArg(extraArgs: string): string | null {
  return extraFlags(extraArgs).find((f) => f === '--spec-type') ?? null
}
