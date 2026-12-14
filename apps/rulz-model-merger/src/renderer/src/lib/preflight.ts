// Pure helpers of the Server page's start check.

/** The ticks that still apply to a new check: the codes that are still a confirm issue in it. */
export function keepTicks(ticked: ReadonlySet<string>, issues: ReadonlyArray<{ level: string; code: string }>): Set<string> {
  const now = new Set(issues.filter((i) => i.level === 'confirm').map((i) => i.code))
  return new Set([...ticked].filter((c) => now.has(c)))
}
