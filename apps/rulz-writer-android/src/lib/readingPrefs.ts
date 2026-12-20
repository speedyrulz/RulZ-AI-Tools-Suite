// Reading comfort: text size and line spacing for the writing editors and the adventure passages. Pure, so it can be tested.

export type TextSize = 'small' | 'medium' | 'large' | 'xlarge'
export type LineSpacing = 'compact' | 'normal' | 'relaxed'

export const TEXT_SIZES: { value: TextSize; label: string; px: number }[] = [
  { value: 'small', label: 'Small', px: 14 },
  { value: 'medium', label: 'Medium', px: 16 },
  { value: 'large', label: 'Large', px: 18 },
  { value: 'xlarge', label: 'Extra large', px: 20 }
]

export const LINE_SPACINGS: { value: LineSpacing; label: string; height: number }[] = [
  { value: 'compact', label: 'Compact', height: 1.5 },
  { value: 'normal', label: 'Normal', height: 1.7 },
  { value: 'relaxed', label: 'Relaxed', height: 1.9 }
]

export const DEFAULT_TEXT_SIZE: TextSize = 'medium'
export const DEFAULT_LINE_SPACING: LineSpacing = 'normal'

/** A stored value as a text size; anything unknown (missing, corrupt, from another version) is the default. */
export function parseTextSize(value: unknown): TextSize {
  return TEXT_SIZES.find((s) => s.value === value)?.value ?? DEFAULT_TEXT_SIZE
}

export function parseLineSpacing(value: unknown): LineSpacing {
  return LINE_SPACINGS.find((s) => s.value === value)?.value ?? DEFAULT_LINE_SPACING
}

export function textSizePx(size: TextSize): number {
  return (TEXT_SIZES.find((s) => s.value === size) ?? TEXT_SIZES[1]).px
}

export function lineHeightOf(spacing: LineSpacing): number {
  return (LINE_SPACINGS.find((s) => s.value === spacing) ?? LINE_SPACINGS[1]).height
}

/** The inline style that sizes reading text. */
export function readingStyle(size: TextSize, spacing: LineSpacing): { fontSize: string; lineHeight: number } {
  return { fontSize: `${textSizePx(size)}px`, lineHeight: lineHeightOf(spacing) }
}
