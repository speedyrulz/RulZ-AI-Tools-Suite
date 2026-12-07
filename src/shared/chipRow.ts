// The home page's chip row never wraps: the categories that do not fit go into a "More" chip.

export interface ChipRowSizes {
  /** The width the row has, in pixels. */
  available: number
  /** The space between two items of the row. */
  gap: number
  /** The widths of the items that are always in the row (All, the divider with its margins, Installed, Updates when shown, the spacer, the view switch). */
  fixedWidth: number
  /** How many items that is, the spacer included, as each one has a gap next to it. */
  fixedCount: number
  /** The widths of the category chips, in order. */
  categoryWidths: readonly number[]
  /** The width of the More chip with nothing picked inside it. */
  morePlainWidth: number
  /** The width of the More chip when it shows category i (it is the picked filter), for every category. */
  moreWithWidths: readonly number[]
}

/**
 * How many of the leading categories stay in the row: the largest number for which the whole row fits.
 * When all of them stay there is no More chip. Otherwise the More chip is counted at the widest it may have to be (the
 * plain one, or the one showing any one of the hidden categories), so the answer does not depend on which category is
 * picked: no category enters or leaves the row when the user picks from the menu. (The chip itself is drawn at its
 * natural width, so the chips after it shift by the difference.) 0 when not even that fits.
 */
export function visibleCategoryCount(s: ChipRowSizes): number {
  return layoutChipRow(s).visible
}

/**
 * The same rule, and whether the row must wrap: true when not even the row with every category inside More fits (a
 * page zoomed in a small window). The row then wraps, as it did before the More chip existed, instead of overflowing.
 */
export function layoutChipRow(s: ChipRowSizes): { visible: number; wrap: boolean } {
  const n = s.categoryWidths.length
  let used = 0
  const widths: number[] = [0]
  for (let k = 0; k < n; k++) {
    used += s.categoryWidths[k]
    widths.push(used)
  }
  for (let k = n; k >= 0; k--) {
    const more = k === n ? 0 : Math.max(s.morePlainWidth, ...s.moreWithWidths.slice(k))
    const items = s.fixedCount + k + (k === n ? 0 : 1)
    const total = s.fixedWidth + widths[k] + more + s.gap * Math.max(0, items - 1)
    if (total <= s.available) return { visible: k, wrap: false }
  }
  return { visible: 0, wrap: true }
}
