// Which options a version of Basalt knows: its data/flags.toml, the table its own programs and server read them from.
import { promises as fs } from 'node:fs'
import { join } from 'node:path'

/** The programs `basalt serve` hands options to; basalt-bench's section does not count. */
const SECTIONS = new Set(['engine', 'server', 'launcher'])
/** The keys of an entry: `NAME.flag` holds its facts, and an entry without that is a switch with only a help text. */
const ENTRY = /^([a-z0-9][a-z0-9-]*)\.(?:flag|help|help_in|doc|doc_in)\s*=/i

/** The option names (without dashes) in the text of a flags.toml, or null when it is not such a table. */
export function parseFlags(toml: string): ReadonlySet<string> | null {
  const names = new Set<string>()
  let counts = false
  // Every entry starts at the beginning of a line; the lines of a longer value are indented or start with a bracket.
  for (const line of toml.split(/\r?\n/)) {
    const section = /^\[([^\]]+)\]\s*(?:#.*)?$/.exec(line)
    if (section) counts = SECTIONS.has(section[1].trim())
    else if (counts) {
      const name = ENTRY.exec(line)?.[1]
      if (name) names.add(name)
    }
  }
  return names.size ? names : null
}

/** The options of the Basalt in `root`; null when its table cannot be read. */
export async function readFlags(root: string): Promise<ReadonlySet<string> | null> {
  try {
    return parseFlags(await fs.readFile(join(root, 'data', 'flags.toml'), 'utf8'))
  } catch {
    return null
  }
}
