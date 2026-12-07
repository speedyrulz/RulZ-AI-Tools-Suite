import { describe, expect, it } from 'vitest'
import { layoutChipRow, visibleCategoryCount, type ChipRowSizes } from '@shared/chipRow'

// Seven categories of 100 px, gap 8, fixed items 600 px in 5 items (divider, Installed, spacer, switch, All).
const base: ChipRowSizes = {
  available: 2000,
  gap: 8,
  fixedWidth: 600,
  fixedCount: 5,
  categoryWidths: Array(7).fill(100),
  morePlainWidth: 70,
  moreWithWidths: Array(7).fill(120)
}
// Everything in the row, no More chip: 600 + 700 + 8 * (5 + 7 - 1).
const ALL = 600 + 700 + 8 * 11

describe('visibleCategoryCount', () => {
  it('keeps every category, and has no More chip, when the whole row fits', () => {
    expect(visibleCategoryCount({ ...base, available: ALL })).toBe(7)
    expect(visibleCategoryCount(base)).toBe(7)
  })

  it('moves the last categories into More as the row narrows, counting the More chip and the gaps', () => {
    // One category less and the More chip (120) comes in: 6 + More = 600 + 600 + 120 + 8 * 11 = 1408, more than all 7.
    expect(visibleCategoryCount({ ...base, available: ALL - 1 })).toBe(5)
    // 5 + More: 600 + 500 + 120 + 8 * 10 = 1300
    expect(visibleCategoryCount({ ...base, available: 1300 })).toBe(5)
    expect(visibleCategoryCount({ ...base, available: 1299 })).toBe(4)
    // 3 + More: 600 + 300 + 120 + 8 * 8 = 1084
    expect(visibleCategoryCount({ ...base, available: 1084 })).toBe(3)
    expect(visibleCategoryCount({ ...base, available: 1083 })).toBe(2)
  })

  it('counts the More chip at the widest it may have to be, whichever category is picked', () => {
    // The plain chip is the wider one: 200 vs 40. 5 + More = 600 + 500 + 200 + 80 = 1380
    const plain = { ...base, morePlainWidth: 200, moreWithWidths: Array(7).fill(40) }
    expect(visibleCategoryCount({ ...plain, available: 1380 })).toBe(5)
    expect(visibleCategoryCount({ ...plain, available: 1379 })).toBe(4)
    // A hidden category's chip is wider (300): it counts only while that category is hidden.
    const wide = { ...base, morePlainWidth: 70, moreWithWidths: [300, 120, 120, 120, 120, 120, 120] }
    // 1 + More(120) = 600 + 100 + 120 + 8 * 6 = 868; with 0 in the row More would be 300 wide: 940.
    expect(visibleCategoryCount({ ...wide, available: 868 })).toBe(1)
    expect(visibleCategoryCount({ ...wide, available: 867 })).toBe(0)
  })

  it('does not depend on which category is picked: the same answer for the same sizes', () => {
    const a = visibleCategoryCount({ ...base, available: 1200 })
    const b = visibleCategoryCount({ ...base, available: 1200, moreWithWidths: [...base.moreWithWidths] })
    expect(a).toBe(b)
  })

  it('gives 0 when not even the More chip with no category fits', () => {
    expect(visibleCategoryCount({ ...base, available: 100 })).toBe(0)
  })

  it('has no More chip when there are no categories', () => {
    expect(visibleCategoryCount({ ...base, categoryWidths: [], moreWithWidths: [], available: 700 })).toBe(0)
  })

  it('is monotonic: a wider row never keeps fewer categories', () => {
    let last = 0
    for (let w = 0; w <= 2000; w += 7) {
      const k = visibleCategoryCount({ ...base, available: w })
      expect(k).toBeGreaterThanOrEqual(last)
      last = k
    }
  })

  it('says the row must wrap when not even every category inside More fits, and not otherwise', () => {
    // 0 + More: 600 + 200 + 8 * 5 = 840 at the widest (More with a category is 120, plain 70, so 120)
    expect(layoutChipRow({ ...base, available: 600 + 120 + 8 * 5 })).toEqual({ visible: 0, wrap: false });
    expect(layoutChipRow({ ...base, available: 600 + 120 + 8 * 5 - 1 })).toEqual({ visible: 0, wrap: true });
    expect(layoutChipRow({ ...base, available: 100 }).wrap).toBe(true);
    expect(layoutChipRow(base)).toEqual({ visible: 7, wrap: false });
  });
})
