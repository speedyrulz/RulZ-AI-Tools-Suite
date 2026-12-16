// What the server says about its node classes, from `/object_info` (port of comfy-core's NodeDefinitions.kt).
import { isObject, isTruthy, own, primContent, type JsonObject } from './json'

export const INT = 'INT'
export const FLOAT = 'FLOAT'
export const BOOLEAN = 'BOOLEAN'
export const STRING = 'STRING'
export const COMBO = 'COMBO'
export const DYNAMIC_COMBO = 'COMFY_DYNAMICCOMBO_V3'

/** Types the stock frontend always draws as a widget, with the value saved in the workflow. */
const CORE_WIDGET_TYPES = new Set([INT, FLOAT, BOOLEAN, STRING, COMBO, DYNAMIC_COMBO])

/** One input of a node class, from the server's `/object_info`. */
export class InputSpec {
  constructor(
    readonly name: string,
    /** `INT`, `IMAGE`, `COMBO`, ... A legacy option list is reported as `COMBO`. */
    readonly type: string,
    readonly options: JsonObject,
    readonly isOptional: boolean,
    /** The choices of a combo, when the definition lists them. */
    readonly choices: unknown[] | null
  ) {}

  /** The input is a socket even though its type would normally get a widget. */
  get forceInput(): boolean {
    return this.flag('forceInput')
  }

  /** A type the stock frontend always draws as a widget, with the value saved in the workflow. */
  get isCoreWidget(): boolean {
    return !this.forceInput && CORE_WIDGET_TYPES.has(this.type)
  }

  /** Inputs whose sockets and widgets the frontend creates at run time (V3 schema). */
  get isDynamic(): boolean {
    return this.type.startsWith('COMFY_')
  }

  flag(option: string): boolean {
    return isTruthy(own(this.options, option))
  }

  /**
   * The value the desktop gives a freshly created widget of this type. Used only when a workflow was saved before
   * the input existed, which is the one case where the saved file has no value. Undefined when there is none.
   */
  widgetDefault(): unknown {
    const raw = own(this.options, 'default')
    const fallback = raw === null ? undefined : raw
    switch (this.type) {
      case INT:
      case FLOAT:
        return fallback === undefined ? 0 : fallback
      case BOOLEAN:
        return fallback === undefined ? false : fallback
      case STRING:
        return fallback === undefined ? '' : fallback
      case COMBO:
        return fallback !== undefined && isTruthy(fallback) ? fallback : this.choices?.[0]
      default:
        return undefined
    }
  }

  /** The inputs that appear under a dynamic combo when `selected` is its value, by their own (not prefixed) names. */
  dynamicInputs(selected: string | null): Map<string, InputSpec> {
    const result = new Map<string, InputSpec>()
    if (this.type !== DYNAMIC_COMBO) return result
    const listed = own(this.options, 'options')
    const all = (Array.isArray(listed) ? listed : []).filter(isObject)
    const matching = all.filter((option) => primContent(own(option, 'key')) === selected)
    // An unknown selection should not make its values look undeclared, so fall back to all of them.
    for (const option of matching.length > 0 ? matching : all) {
      const inputs = own(option, 'inputs')
      for (const spec of parseInputs(isObject(inputs) ? inputs : null, null)) result.set(spec.name, spec)
    }
    return result
  }
}

/**
 * Reads an `{"required": {...}, "optional": {...}}` block in the order the frontend creates the inputs: required ones
 * in `input_order`, then optional ones, then any not listed.
 */
export function parseInputs(input: JsonObject | null, order: JsonObject | null): InputSpec[] {
  const specs = new Map<string, InputSpec>()
  for (const [section, optional] of [['required', false], ['optional', true]] as const) {
    const block = own(input, section)
    if (!isObject(block)) continue
    for (const [name, spec] of Object.entries(block)) {
      if (!specs.has(name)) specs.set(name, parseSpec(name, spec, optional))
    }
  }
  if (order === null) return [...specs.values()]

  const ordered = new Map<string, InputSpec>()
  for (const [section, optional] of [['required', false], ['optional', true]] as const) {
    const names = own(order, section)
    for (const name of Array.isArray(names) ? names : []) {
      const key = primContent(name)
      const spec = key === null ? undefined : specs.get(key)
      if (spec !== undefined && spec.isOptional === optional && !ordered.has(spec.name)) ordered.set(spec.name, spec)
    }
  }
  for (const spec of specs.values()) if (!ordered.has(spec.name)) ordered.set(spec.name, spec)
  return [...ordered.values()]
}

function parseSpec(name: string, spec: unknown, optional: boolean): InputSpec {
  const head = Array.isArray(spec) ? spec[0] : spec
  const second = Array.isArray(spec) ? spec[1] : undefined
  const options: JsonObject = isObject(second) ? second : {}
  if (Array.isArray(head)) return new InputSpec(name, COMBO, options, optional, [...head])
  const type = primContent(head)
  if (type !== null) {
    const listed = own(options, 'options')
    return new InputSpec(name, type, options, optional, Array.isArray(listed) ? [...listed] : null)
  }
  return new InputSpec(name, '*', options, optional, null)
}

/** What the server says about one node class. */
export class NodeDefinition {
  private readonly byName = new Map<string, InputSpec>()

  constructor(
    readonly name: string,
    readonly displayName: string,
    /** In the order the desktop creates them, which is also the order of positional widget values. */
    readonly inputs: InputSpec[],
    readonly isOutputNode: boolean,
    /** Menu path such as `model/loaders` or `sampling`. Custom packs use their own names. */
    readonly category = '',
    /** Output types in slot order, such as `LATENT` or `IMAGE`. */
    readonly outputTypes: string[] = []
  ) {
    for (const spec of inputs) this.byName.set(spec.name, spec)
  }

  /** The title the desktop shows for a node that was never renamed. */
  get defaultTitle(): string {
    return this.displayName.length > 0 ? this.displayName : this.name
  }

  input(name: string): InputSpec | undefined {
    return this.byName.get(name)
  }

  /**
   * Finds the definition of a widget by the name it is saved under. Besides plain inputs this covers the inputs of a
   * dynamic combo, saved as `combo.child` (and `combo.child.grandchild` when combos are nested). `valueOf` returns the
   * saved value of another widget on the same node; it is how the selected option of each combo on the way is known.
   */
  widget(name: string, valueOf: (widget: string) => unknown): InputSpec | undefined {
    const plain = this.byName.get(name)
    if (plain !== undefined) return plain
    let scope = this.byName
    let prefix = ''
    let rest = name
    for (;;) {
      // Try the longest parent name first, since input names may themselves contain dots.
      let parent: InputSpec | undefined
      let parentName = ''
      for (let dot = rest.lastIndexOf('.'); dot > 0; dot = rest.lastIndexOf('.', dot - 1)) {
        const candidate = scope.get(rest.slice(0, dot))
        if (candidate?.type === DYNAMIC_COMBO) {
          parent = candidate
          parentName = rest.slice(0, dot)
          break
        }
      }
      if (parent === undefined) return undefined
      prefix += `${parentName}.`
      rest = rest.slice(parentName.length + 1)
      const selected = primContent(valueOf(prefix.slice(0, -1)))
      scope = parent.dynamicInputs(selected)
      const found = scope.get(rest)
      if (found !== undefined) return found
    }
  }
}

function parseDefinition(name: string, json: JsonObject): NodeDefinition {
  const display = own(json, 'display_name')
  const category = own(json, 'category')
  const input = own(json, 'input')
  const order = own(json, 'input_order')
  const output = own(json, 'output')
  return new NodeDefinition(
    name,
    // Some classes report `"display_name": null`; the desktop then shows the class name.
    typeof display === 'string' ? display : '',
    parseInputs(isObject(input) ? input : null, isObject(order) ? order : null),
    isTruthy(own(json, 'output_node')),
    typeof category === 'string' ? category : '',
    // A list of choices as an output type is a combo.
    (Array.isArray(output) ? output : []).map((type) => primContent(type) ?? 'COMBO')
  )
}

/** Node definitions for the classes a workflow uses. Unknown classes simply are not in it. */
export class NodeDefinitions {
  constructor(private readonly byClass: Map<string, NodeDefinition>) {}

  get(type: string): NodeDefinition | undefined {
    return this.byClass.get(type)
  }

  get size(): number {
    return this.byClass.size
  }

  /** The definitions of both, where `other` wins on a class both have. */
  plus(other: NodeDefinitions): NodeDefinitions {
    return new NodeDefinitions(new Map([...this.byClass, ...other.byClass]))
  }
}

/** Parses a `/object_info` or `/object_info/<class>` response: an object keyed by class name. */
export function parseDefinitions(objectInfo: Record<string, unknown>): NodeDefinitions {
  const byClass = new Map<string, NodeDefinition>()
  for (const [name, value] of Object.entries(objectInfo)) {
    if (isObject(value)) byClass.set(name, parseDefinition(name, value))
  }
  return new NodeDefinitions(byClass)
}
