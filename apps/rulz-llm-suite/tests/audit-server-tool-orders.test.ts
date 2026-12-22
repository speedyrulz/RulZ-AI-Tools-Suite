// The remembered tool orders: tools sent exactly as before keep their order, whatever other lists were seen meanwhile.
import { describe, expect, it } from 'vitest'
import { ToolOrders } from '../src/main/server/requestFixes'

describe('ToolOrders', () => {
  it('does not reorder a list it has seen because a longer one with the same names came later', () => {
    const orders = new ToolOrders()
    expect(orders.order(['a', 'b'])).toEqual(['a', 'b'])
    // Another program: less than half its names are known, so it is taken as sent.
    expect(orders.order(['c', 'b', 'd', 'e', 'a'])).toEqual(['c', 'b', 'd', 'e', 'a'])
    expect(orders.order(['a', 'b'])).toEqual(['a', 'b'])
    expect(orders.order(['a', 'b', 'd', 'c', 'e'])).toEqual(['c', 'b', 'd', 'e', 'a'])
  })
})
