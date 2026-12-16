// Small helpers for reading parsed JSON the way the Kotlin converter (comfy-core) reads kotlinx JsonElements.
//
// Two rules run through this whole folder:
//  - JSON null and "not there" are different. Kotlin tells them apart (JsonNull is a value), so code here never uses
//    `??` on a JSON value: it checks `=== undefined`.
//  - A key in a file can be anything, '__proto__' and 'constructor' included. Reads go through own() and objects are
//    built from Maps with Object.fromEntries (which defines properties instead of assigning them).

export type JsonObject = Record<string, unknown>

export function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** The value of an own key, or undefined. A plain `obj[key]` would answer for 'constructor' and the like. */
export function own(obj: JsonObject | null | undefined, key: string): unknown {
  return obj !== null && obj !== undefined && Object.hasOwn(obj, key) ? obj[key] : undefined
}

/** Kotlin's `JsonPrimitive.content`: the text of a string, number, boolean or null. Null for objects, arrays and absence. */
export function primContent(value: unknown): string | null {
  if (value === null) return 'null'
  if (typeof value === 'string') return value
  if (typeof value === 'number' || typeof value === 'boolean') return String(value)
  return null
}

/** Ids and slot numbers are numbers in most files and strings in some: both are text. JSON null is no id. */
export function scalar(value: unknown): string | null {
  return value === null ? null : primContent(value)
}

/** A string, and only a string. */
export function str(value: unknown): string | null {
  return typeof value === 'string' ? value : null
}

/** Kotlin's toIntOrNull on a primitive's text (a whole number inside 32 bits), after JSON.parse turned 4.0 into 4. */
export function toInt(value: unknown): number | null {
  const text = scalar(value)
  if (text === null || !/^[+-]?\d+$/.test(text)) return null
  const n = Number(text)
  return n >= -2147483648 && n <= 2147483647 ? n : null
}

/** JavaScript truthiness, which is what the frontend applies to option flags. */
export function isTruthy(value: unknown): boolean {
  if (value === null || value === undefined) return false
  if (typeof value === 'string') return value.length > 0
  if (typeof value === 'number') return value !== 0 && !Number.isNaN(value)
  if (typeof value === 'boolean') return value
  return true
}

/** The objects in an array, in order; anything else in it is skipped. */
export function objectsIn(value: unknown): JsonObject[] {
  return Array.isArray(value) ? value.filter(isObject) : []
}

/** A JavaScript object lists whole-number keys first, so the order of such keys in a parsed file is not the file's. */
export function isArrayIndexKey(key: string): boolean {
  return /^(0|[1-9][0-9]{0,9})$/.test(key) && Number(key) < 4294967295
}

/** True when no key was moved by the whole-number rule, that is, when Object.keys shows the saved order. */
export function orderIsKnown(keys: string[]): boolean {
  return !keys.some(isArrayIndexKey)
}

/** Deep equality for JSON values; numbers compare by value (JSON.parse already made 7 and 7.0 the same number). */
export function sameJson(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((item, i) => sameJson(item, b[i]))
  if (isObject(a) && isObject(b)) {
    const keys = Object.keys(a)
    return keys.length === Object.keys(b).length && keys.every((key) => Object.hasOwn(b, key) && sameJson(a[key], b[key]))
  }
  return false
}
