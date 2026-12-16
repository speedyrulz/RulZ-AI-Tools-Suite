// The workflow converter against the real ComfyUI frontend (the recorded public cases) and the rules the Kotlin tests of
// comfy-core pin down (PromptBuilderTest, FrontendRulesTest, WorkflowFormTest).
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  applyValues,
  buildForm,
  convert,
  fieldId,
  nameWidgets,
  nodeTypes,
  parseDefinitions,
  parseFieldId,
  parseWorkflow,
  resolveDynamicPrompt,
  valueOf,
  widgetKey,
  type ConversionResult,
  type NodeDefinitions
} from '../src/main/workflows/convert'
import { PackMetadata, SlotTypes, formatDate, replacePlaceholders } from '../src/main/workflows/convert/text'
import {
  checkForms,
  combo,
  definitions,
  inputsOf,
  output,
  problemsOrFail,
  promptOrFail,
  socket,
  spec,
  widgetSocket,
  workflow,
  type GraphBuilder
} from './helpers/workflowGraphs'

const FIXTURES = join(__dirname, 'fixtures', 'workflows')
const read = (...parts: string[]): unknown => JSON.parse(readFileSync(join(FIXTURES, ...parts), 'utf8'))

/** A random source that picks the first option (0), or the last (anything else) of every {a|b|...} block. */
const pick = (index: number) => (): number => (index === 0 ? 0 : 0.99)

function deepFreeze<T>(value: T): T {
  if (typeof value === 'object' && value !== null && !Object.isFrozen(value)) {
    Object.freeze(value)
    for (const child of Object.values(value)) deepFreeze(child)
  }
  return value
}

describe('golden: the converter against the frontend (1.61.17)', () => {
  const manifest = read('manifest.json') as { workflows: string[] }
  const defs = parseDefinitions(read('object_info.json') as Record<string, unknown>)

  it('has the eight public cases', () => {
    expect(manifest.workflows.length).toBeGreaterThanOrEqual(8)
  })

  for (const name of manifest.workflows) {
    it(`converts ${name} to the prompt the frontend sent`, () => {
      const result = convert(parseWorkflow(read('workflows', `${name}.json`)), defs)
      if (!result.ok) throw new Error(`${name} was refused:\n` + result.problems.map((p) => p.message).join('\n'))
      const expected = read('prompts', `${name}.json`) as Record<string, unknown>
      expect(result.warnings).toEqual([])
      expect(result.graph).toEqual(expected)
      // Same nodes in the same order, as the frontend's object lists them.
      expect(Object.keys(result.graph)).toEqual(Object.keys(expected))
    })
  }
})

describe('PromptBuilder rules the golden cases cannot pin down', () => {
  const defs = definitions((add) => {
    add('Loader', { required: [['ckpt', combo('a.safetensors')]], displayName: 'Load Checkpoint' })
    add('Encode', { required: [['clip', spec('CLIP')], ['text', spec('STRING', { dynamicPrompts: true })]] })
    add('Sampler', {
      required: [
        ['model', spec('MODEL')],
        ['seed', spec('INT', { control_after_generate: true })],
        ['steps', spec('INT', { default: 20 })],
        ['positive', spec('CONDITIONING')]
      ]
    })
    add('Filter', { required: [['image', spec('IMAGE')], ['strength', spec('FLOAT', { default: 0.5 })]] })
    add('Join', { required: [['a', spec('STRING')], ['b', spec('STRING')]] })
    add('LoadImage', { required: [['image', [['a.png'], { image_upload: true }]]] })
    add('SaveImage', { required: [['images', spec('IMAGE')], ['filename_prefix', spec('STRING')]] })
    add('Text', { required: [['value', spec('STRING')]] })
    add('Generate', {
      required: [
        ['prompt', spec('STRING')],
        [
          'mode',
          spec('COMFY_DYNAMICCOMBO_V3', {
            options: [
              { key: 'on', inputs: { required: { temperature: spec('FLOAT'), top_k: spec('INT') } } },
              { key: 'off', inputs: { required: {} } }
            ]
          })
        ],
        ['images', spec('COMFY_AUTOGROW_V3', { template: {} })]
      ]
    })
    add('WebcamCapture', { required: [['image', spec('WEBCAM')]] })
    add('Wide', { required: [['prompt', spec('STRING')], ['image', spec('IMAGE')]] })
    add('Show', { required: [['source', spec('*')]] })
    add('LoadVideo', { required: [['file', [['a.mp4'], { video_upload: true }]]] })
    add('VHS_VideoCombine', { required: [['images', spec('IMAGE')], ['frame_rate', spec('FLOAT')]] })
    add('LoadImageBatchHEIC', { required: [['image', combo('one.png')], ['output_mode', spec('BOOLEAN')], ['image_list', spec('STRING')]] })
  })

  const image = [output('IMAGE', 'IMAGE')]

  const run = (build: (g: GraphBuilder) => void, options = {}): ConversionResult => convert(workflow(build), defs, options)

  /** Converts and requires a clean result: a prompt and no warnings. */
  const clean = (build: (g: GraphBuilder) => void, options = {}) => {
    const result = run(build, options)
    expect(result.warnings).toEqual([])
    return promptOrFail(result)
  }

  it('a whole node entry has inputs, class and meta', () => {
    const graph = clean((g) => {
      g.node(1, 'Loader', { outputs: [output('MODEL', 'MODEL')], widgets: { ckpt: 'a.safetensors' } })
      g.node(2, 'Sampler', {
        inputs: [socket('model', 'MODEL', 1), socket('positive', 'CONDITIONING'), widgetSocket('seed', 'INT'), widgetSocket('steps', 'INT')],
        widgets: { seed: 5, control_after_generate: 'randomize', steps: 30 },
        title: 'Main pass',
        properties: { cnr_id: 'comfy-core', ver: 'v0.45.0', aux_id: 'not a repo' }
      })
      g.link(1, 1, 0, 2, 0, 'MODEL')
    })
    expect(graph).toEqual({
      '1': { inputs: { ckpt: 'a.safetensors' }, class_type: 'Loader', _meta: { title: 'Load Checkpoint' } },
      '2': {
        inputs: { seed: 5, steps: 30, model: ['1', 0] },
        class_type: 'Sampler',
        _meta: { title: 'Main pass', cnr_id: 'comfy-core', ver: '0.45.0' }
      }
    })
  })

  it('dynamic combo children and growing inputs are sent', () => {
    const graph = clean((g) => {
      g.node(1, 'LoadImage', { outputs: image, widgets: { image: 'a.png', upload: 'image' } })
      g.node(2, 'Generate', {
        inputs: [socket('images.image_1', 'IMAGE', 1), widgetSocket('prompt', 'STRING'), widgetSocket('mode', 'COMFY_DYNAMICCOMBO_V3')],
        widgets: { prompt: 'hi', mode: 'on', 'mode.temperature': 0.7, 'mode.top_k': 40 }
      })
      g.link(1, 1, 0, 2, 0, 'IMAGE')
    })
    expect(inputsOf(graph, '1')).toEqual({ image: 'a.png' }) // the upload button is not an input
    expect(inputsOf(graph, '2')).toEqual({ prompt: 'hi', mode: 'on', 'mode.temperature': 0.7, 'mode.top_k': 40, 'images.image_1': ['1', 0] })
  })

  it('a choice in a prompt is picked at random only where the class allows it', () => {
    const graph = clean(
      (g) => {
        g.node(1, 'Encode', { widgets: { text: 'a {red|green|blue} ball' } })
        g.node(2, 'Text', { widgets: { value: 'a {red|green|blue} ball' } })
      },
      { random: () => 0.7 } // floor(0.7 * 3) = 2
    )
    expect((inputsOf(graph, '1') as Record<string, unknown>).text).toBe('a blue ball')
    expect((inputsOf(graph, '2') as Record<string, unknown>).value).toBe('a {red|green|blue} ball')
  })

  it('a date in a file name prefix uses the clock', () => {
    const graph = clean(
      (g) => g.node(1, 'SaveImage', { widgets: { filename_prefix: '%date:yyyy-MM-dd_hh-mm-ss%/shot' } }),
      { now: () => new Date(2026, 10, 12, 9, 5, 7) }
    )
    expect((inputsOf(graph, '1') as Record<string, unknown>).filename_prefix).toBe('2026-11-12_09-05-07/shot')
  })

  it('numbers keep the value JSON.parse gave them', () => {
    // The frontend reads the same text with JSON.parse, so a seed past 2^53 loses digits there too; nothing is added.
    const parsed = parseWorkflow(
      JSON.parse('{"nodes":[{"id":1,"type":"Sampler","mode":0,"inputs":[],"outputs":[],"properties":{},"widgets_values_named":{"seed":18446744073709551615,"steps":1e+21}}],"links":[]}')
    )
    const graph = promptOrFail(convert(parsed, defs))
    expect(inputsOf(graph, '1')).toEqual({ seed: 18446744073709552000, steps: 1e21 })
  })

  it('a list value is boxed so it is not taken for a link', () => {
    const graph = clean((g) => g.node(1, 'Text', { widgets: { value: ['7', 0] } }))
    expect((inputsOf(graph, '1') as Record<string, unknown>).value).toEqual({ __value__: ['7', 0] })
  })

  it('nodes are listed the way a JavaScript object lists them', () => {
    const graph = clean((g) => {
      g.subgraph('sg', [], [['out', 'STRING']], (s) => {
        s.node(21, 'Text', { outputs: [output('STRING', 'STRING')], widgets: { value: 'x' } })
        s.link(101, 21, 0, -20, 0, 'STRING')
      })
      g.node(7, 'sg', { outputs: [output('out', 'STRING')] })
      g.node(10, 'Text', { widgets: { value: 'ten' } })
      g.node(2, 'Text', { widgets: { value: 'two' } })
    })
    expect(Object.keys(graph)).toEqual(['2', '10', '7:21'])
  })

  // Copies embedded in images and history leave out unconnected widget inputs.

  it('a value typed on a subgraph instance is found without its input slot', () => {
    const graph = clean((g) => {
      g.subgraph('sg', [['clip', 'CLIP'], ['text', 'STRING']], [['out', 'CONDITIONING']], (s) => {
        s.node(21, 'Encode', {
          inputs: [socket('clip', 'CLIP', 101), widgetSocket('text', 'STRING', 102)],
          outputs: [output('CONDITIONING', 'CONDITIONING')],
          widgets: { text: 'inner' }
        })
        s.link(101, -10, 0, 21, 0, 'CLIP')
        s.link(102, -10, 1, 21, 1, 'STRING')
        s.link(103, 21, 0, -20, 0, 'CONDITIONING')
      })
      g.node(1, 'Loader', { outputs: [output('MODEL', 'MODEL'), output('CLIP', 'CLIP')], widgets: { ckpt: 'a.safetensors' } })
      // The "text" slot is gone; only its value remains.
      g.node(7, 'sg', { inputs: [socket('clip', 'CLIP', 1)], outputs: [output('out', 'CONDITIONING')], widgets: { text: 'a castle' } })
      g.link(1, 1, 1, 7, 0, 'CLIP')
    })
    expect(inputsOf(graph, '7:21')).toEqual({ text: 'a castle', clip: ['1', 1] })
  })

  it('a bypassed node is judged by its full input list', () => {
    const graph = clean((g) => {
      g.node(1, 'Text', { outputs: [output('STRING', 'STRING')], widgets: { value: 'source' } })
      // Live, this node has inputs a and b. The copy lists only b, because a is unconnected. The input opposite the
      // output is still a, so nothing is passed on.
      g.node(2, 'Join', { inputs: [widgetSocket('b', 'STRING', 1)], outputs: [output('STRING', 'STRING')], widgets: { a: '', b: '' }, mode: 4 })
      g.node(3, 'Text', { inputs: [widgetSocket('value', 'STRING', 2)], widgets: { value: 'own value' } })
      g.link(1, 1, 0, 2, 0, 'STRING')
      g.link(2, 2, 0, 3, 0, 'STRING')
    })
    expect((inputsOf(graph, '3') as Record<string, unknown>).value).toBe('own value')
  })

  // Old files with widget values only as a list

  it('positional values are matched to widgets', () => {
    const graph = clean((g) => {
      g.node(1, 'Sampler', { positional: [5, 'randomize', 30] })
      g.node(2, 'LoadImage', { positional: ['a.png'] })
      g.node(3, 'LoadImage', { positional: ['b.png', 'image'] })
    })
    expect(inputsOf(graph, '1')).toEqual({ seed: 5, steps: 30 })
    expect(inputsOf(graph, '2')).toEqual({ image: 'a.png' })
    expect(inputsOf(graph, '3')).toEqual({ image: 'b.png' })
  })

  it('positional values that do not fit are refused', () => {
    const problems = problemsOrFail(run((g) => g.node(1, 'Sampler', { positional: [5, 30] })))
    expect(problems.map((p) => p.kind)).toEqual(['AMBIGUOUS_WIDGET_VALUES'])
    expect(problems[0].nodeId).toBe('1')
  })

  // Refusals

  it('a node the server does not have is refused by name', () => {
    const problems = problemsOrFail(run((g) => g.node(3, 'Fast Groups Bypasser (rgthree)')))
    expect(problems).toHaveLength(1)
    expect(problems[0].kind).toBe('UNKNOWN_NODE_TYPE')
    expect(problems[0].nodeId).toBe('3')
    expect(problems[0].message).toContain('Fast Groups Bypasser (rgthree)')
  })

  it('a muted unknown node does not matter', () => {
    const graph = clean((g) => {
      g.node(3, 'Fast Groups Bypasser (rgthree)', { mode: 2 })
      g.node(4, 'Text', { widgets: { value: 'x' } })
    })
    expect(Object.keys(graph)).toEqual(['4'])
  })

  it('a link that is not in the file is refused', () => {
    const problems = problemsOrFail(run((g) => g.node(1, 'Sampler', { inputs: [socket('model', 'MODEL', 99)], widgets: { seed: 1, steps: 1 } })))
    expect(problems).toHaveLength(1)
    expect(problems[0].kind).toBe('BROKEN_LINK')
    expect(problems[0].message).toContain('link 99')
  })

  it('a loop of bypassed nodes is refused', () => {
    const problems = problemsOrFail(
      run((g) => {
        g.node(1, 'Filter', { inputs: [socket('image', 'IMAGE', 2)], outputs: image, mode: 4 })
        g.node(2, 'Filter', { inputs: [socket('image', 'IMAGE', 1)], outputs: image, mode: 4 })
        g.node(3, 'SaveImage', { inputs: [socket('images', 'IMAGE', 3)], widgets: { filename_prefix: 'x' } })
        g.link(1, 1, 0, 2, 0, 'IMAGE')
        g.link(2, 2, 0, 1, 0, 'IMAGE')
        g.link(3, 1, 0, 3, 0, 'IMAGE')
      })
    )
    expect(problems.map((p) => p.kind)).toEqual(['CIRCULAR_REFERENCE'])
  })

  it('a subgraph that contains itself is refused', () => {
    const problems = problemsOrFail(
      run((g) => {
        g.subgraph('sg', [], [], (s) => s.node(21, 'sg'))
        g.node(7, 'sg')
      })
    )
    expect(problems.map((p) => p.kind)).toEqual(['CIRCULAR_REFERENCE'])
  })

  it('a node that captures from the desktop is refused', () => {
    const problems = problemsOrFail(run((g) => g.node(1, 'WebcamCapture')))
    expect(problems).toHaveLength(1)
    expect(problems[0].kind).toBe('NEEDS_DESKTOP')
  })

  it('widgets exposed in the old proxy form are refused', () => {
    const problems = problemsOrFail(
      run((g) => {
        g.subgraph('sg', [], [], (s) => s.node(21, 'Text', { widgets: { value: 'x' } }))
        g.node(7, 'sg', { properties: { proxyWidgets: [['21', 'value']] } })
      })
    )
    expect(problems.map((p) => p.kind)).toEqual(['UNSUPPORTED'])
  })

  // Warnings

  it('an extension widget the server does not declare is sent with a warning', () => {
    const result = run((g) => g.node(1, 'Filter', { widgets: { strength: 1, mystery: 'x' } }))
    expect(inputsOf(promptOrFail(result), '1')).toEqual({ strength: 1, mystery: 'x' })
    expect(result.warnings.map((w) => w.kind)).toEqual(['UNDECLARED_WIDGET'])
    expect(result.warnings[0].message).not.toContain('"x"')
  })

  it('a widget added to the class after the save gets its default', () => {
    const result = run((g) => {
      g.node(1, 'Filter', { widgets: {} })
      g.node(2, 'Sampler', { widgets: { seed: 9, control_after_generate: 'fixed' } })
    })
    const graph = promptOrFail(result)
    expect(inputsOf(graph, '1')).toEqual({ strength: 0.5 })
    expect(inputsOf(graph, '2')).toEqual({ seed: 9, steps: 20 })
    expect(result.warnings.map((w) => w.kind)).toEqual(['DEFAULT_USED', 'DEFAULT_USED'])
  })

  it('the classes a workflow needs are listed', () => {
    const wf = workflow((g) => {
      g.subgraph('sg', [], [], (s) => s.node(21, 'Encode'))
      g.node(7, 'sg')
      g.node(1, 'Loader')
      g.node(2, 'Reroute')
    })
    expect(nodeTypes(wf)).toEqual(['Encode', 'Loader', 'Reroute'])
  })

  it('an API-format file is rejected with a clear message', () => {
    expect(() => parseWorkflow({ '1': { class_type: 'KSampler', inputs: {} } })).toThrow(/API format/)
    expect(() => parseWorkflow({ nodes: {} })).toThrow(/API format/)
    expect(() => parseWorkflow([])).toThrow(/JSON object/)
  })

  it('refuses a file whose subgraph has no id, and a node without one, in plain sentences', () => {
    expect(() => parseWorkflow({ nodes: [{ type: 'x' }] })).toThrow('A node has no id.')
    expect(() => parseWorkflow({ nodes: [], definitions: { subgraphs: [{ name: 'x', nodes: [] }] } })).toThrow('A subgraph definition has no id.')
  })

  it('keys that are names on Object.prototype are plain widget names', () => {
    const wf = parseWorkflow(
      JSON.parse(
        '{"nodes":[{"id":1,"type":"Filter","mode":0,"inputs":[],"outputs":[],"widgets_values_named":{"strength":2,"constructor":"c","__proto__":"p"}}],"links":[]}'
      )
    )
    const result = convert(wf, defs)
    const entry = promptOrFail(result)['1']
    expect(Object.keys(entry.inputs).sort()).toEqual(['__proto__', 'constructor', 'strength'])
    expect(Object.getPrototypeOf(entry.inputs)).toBe(Object.prototype)
    expect(result.warnings.map((w) => w.kind)).toEqual(['UNDECLARED_WIDGET', 'UNDECLARED_WIDGET'])
    for (const warning of result.warnings) expect(warning.message).not.toMatch(/"[cp]"/)
  })

  it('no refusal or warning holds a widget value', () => {
    const secret = 'sk-secret-value-123'
    const result = run((g) => {
      g.node(1, 'Filter', { widgets: { strength: 1, mystery: secret } })
      g.node(2, 'Sampler', { positional: [secret, 30] })
      g.node(3, 'Fast Groups Bypasser (rgthree)', { widgets: { note: secret } })
    })
    const issues = [...result.warnings, ...(result.ok ? [] : result.problems)]
    expect(issues.length).toBeGreaterThanOrEqual(3)
    for (const issue of issues) expect(issue.message).not.toContain(secret)
  })

  it('a value a default message quotes is the default of the class, not a primitive node value', () => {
    const result = run((g) => {
      g.node(1, 'PrimitiveNode', { outputs: [{ name: 'FLOAT', type: 'FLOAT', widget: { name: 'strength' } }], widgets: { value: 0.123 } })
      g.node(2, 'Filter', { inputs: [{ name: 'strength', type: 'FLOAT', widget: { name: 'strength' }, link: 1 }], widgets: {} })
      g.link(1, 1, 0, 2, 0, 'FLOAT')
    })
    expect(inputsOf(promptOrFail(result), '2')).toEqual({ strength: 0.123 })
    for (const warning of result.warnings) expect(warning.message).not.toContain('0.123')
  })

  // Rules found against frontend 1.61.17 (see known.ts and liveInputs in prompt.ts)

  it('a bypassed node passes on the input at the output position of the DEFINITION order, not of the saved order', () => {
    const wide = (downstream: string) =>
      clean((g) => {
        g.node(1, 'LoadImage', { outputs: image, widgets: { image: 'a.png' } })
        // Saved the old way (sockets first): image at position 0. Live in 1.61.17: prompt (unconnected) is at 0.
        g.node(2, 'Wide', {
          inputs: [socket('image', 'IMAGE', 1), widgetSocket('prompt', 'STRING')],
          outputs: image,
          widgets: { prompt: 'p' },
          mode: 4
        })
        g.node(3, downstream, {
          inputs: [socket(downstream === 'Show' ? 'source' : 'image', downstream === 'Show' ? '*' : 'IMAGE', 2)],
          widgets: downstream === 'Filter' ? { strength: 0.5 } : undefined
        })
        g.link(1, 1, 0, 2, 0, 'IMAGE')
        g.link(2, 2, 0, 3, 0, 'IMAGE')
      })
    // A wanted type of "*" takes the input at the output's position: the unconnected one, so nothing is passed on.
    expect(inputsOf(wide('Show'), '3')).toEqual({})
    // A typed input finds the first input of its type, wherever it is.
    expect(inputsOf(wide('Filter'), '3')).toEqual({ strength: 0.5, image: ['1', 0] })
  })

  it('serialize:false widgets of known packs are not sent, and their absence is no warning', () => {
    const result = run((g) => {
      g.node(1, 'VHS_VideoCombine', { widgets: { frame_rate: 8, videopreview: { hidden: false, paused: false } } })
    })
    expect(inputsOf(promptOrFail(result), '1')).toEqual({ frame_rate: 8 })
    expect(result.warnings).toEqual([])
  })

  it('LoadVideo sends the empty preview text the frontend adds to it', () => {
    const graph = clean((g) => g.node(1, 'LoadVideo', { widgets: { file: 'a.mp4', upload: 'video' } }))
    expect(inputsOf(graph, '1')).toEqual({ file: 'a.mp4', 'video-preview': '' })
  })

  it('Load Image Batch (HEIC) sends its queue as the image list in list mode, and nothing otherwise', () => {
    const batch = (outputMode: boolean) =>
      clean((g) =>
        g.node(1, 'LoadImageBatchHEIC', {
          widgets: { image: 'one.png', output_mode: outputMode, image_list: 'stale', queue: '3 left' },
          properties: { rulz_queue: ['one.png', 'two.png', 'three.png'] }
        })
      )
    expect(inputsOf(batch(true), '1')).toEqual({ image: 'one.png', output_mode: true, image_list: 'one.png\ntwo.png\nthree.png' })
    expect(inputsOf(batch(false), '1')).toEqual({ image: 'one.png', output_mode: false, image_list: '' })
  })

  // dynamic: 'keep'

  it("dynamic: 'keep' leaves {a|b} raw and names the inputs; 'resolve' resolves them", () => {
    const build = (g: GraphBuilder): void => {
      g.node(1, 'Encode', { widgets: { text: 'a {red|green} ball // note' } })
      g.node(2, 'Text', { widgets: { value: 'a {red|green} ball' } })
      g.node(3, 'Encode', { inputs: [widgetSocket('text', 'STRING', 5)], widgets: { text: 'covered {a|b}' } })
      g.node(4, 'Text', { outputs: [output('STRING', 'STRING')], widgets: { value: 'from a link' } })
      g.link(5, 4, 0, 3, 0, 'STRING')
    }
    const kept = run(build, { dynamic: 'keep' })
    expect(kept.ok && kept.dynamic).toEqual([{ node: '1', input: 'text' }])
    expect((inputsOf(promptOrFail(kept), '1') as Record<string, unknown>).text).toBe('a {red|green} ball // note')
    expect((inputsOf(promptOrFail(kept), '3') as Record<string, unknown>).text).toEqual(['4', 0])

    const resolved = run(build, { random: pick(1) })
    expect(resolved.ok && resolved.dynamic).toEqual([{ node: '1', input: 'text' }])
    expect((inputsOf(promptOrFail(resolved), '1') as Record<string, unknown>).text).toBe('a green ball ')
  })
})

describe('FrontendText, SlotTypes and PackMetadata', () => {
  const dynamic = (text: string, index = 0): string => resolveDynamicPrompt(text, pick(index))

  it('dynamic prompts pick one option', () => {
    expect(dynamic('a {red|green} ball', 0)).toBe('a red ball')
    expect(dynamic('a {red|green} ball', 1)).toBe('a green ball')
    expect(dynamic('plain text')).toBe('plain text')
    expect(dynamic('a {} b')).toBe('a  b') // an empty block has one empty option
  })

  it('dynamic prompt options may nest', () => {
    expect(dynamic('{big {red|blue}|small}', 0)).toBe('big red')
    expect(dynamic('{big {red|blue}|small}', 1)).toBe('small')
  })

  it('dynamic prompt escapes give literal characters', () => {
    expect(dynamic(String.raw`\{not a choice\}`)).toBe('{not a choice}')
    expect(dynamic(String.raw`{a\|b}`)).toBe('a|b')
    // What JavaScript does with a backslash at the very end of the text.
    expect(dynamic('end\\')).toBe('end\\undefined')
  })

  it('dynamic prompts lose their comments', () => {
    expect(dynamic('keep /* drop */ this')).toBe('keep  this')
    expect(dynamic('first// note\nsecond')).toBe('first\nsecond')
    // The same rule eats the rest of a URL. The desktop does this too.
    expect(dynamic('see http://example.com/page')).toBe('see http:')
  })

  const moment = new Date(2026, 2, 4, 5, 6, 7)

  it('dates are formatted like the frontend', () => {
    expect(formatDate('yyyy-MM-dd hh:mm:ss', moment)).toBe('2026-03-04 05:06:07')
    expect(formatDate('yy/M/d', moment)).toBe('26/3/4')
    expect(formatDate('yyy', moment)).toBe('yyy') // three letters are not a year
  })

  it('placeholders are filled from widgets and the clock', () => {
    const values = new Map([
      ['Sampler.seed', '42'],
      ['Positive.text', 'a/b:c']
    ])
    const fill = (text: string): string => replacePlaceholders(text, moment, (node, widget) => values.get(`${node}.${widget}`) ?? null)
    expect(fill('%Sampler.seed%_%Positive.text%')).toBe('42_a_b_c')
    expect(fill('%date:yyyy-MM%')).toBe('2026-03')
    expect(fill('%width%x%height%')).toBe('%width%x%height%') // the server's own placeholders are left alone
    expect(fill('%Nobody.value%')).toBe('%Nobody.value%')
    // The frontend splits on dots before it looks for "date:", which gives these two results.
    expect(fill('%date:yyyy.MM%')).toBe('%date:yyyy.MM%')
    expect(fill('%date:yyyy.MM.dd%')).toBe('2026')
  })

  it('slot types match like litegraph', () => {
    expect(SlotTypes.isValidConnection('IMAGE', 'IMAGE')).toBe(true)
    expect(SlotTypes.isValidConnection('IMAGE', 'image')).toBe(true)
    expect(SlotTypes.isValidConnection('*', 'LATENT')).toBe(true)
    expect(SlotTypes.isValidConnection('LATENT', '')).toBe(true)
    expect(SlotTypes.isValidConnection('IMAGE,MASK', 'MASK')).toBe(true)
    expect(SlotTypes.isValidConnection('IMAGE,MASK', 'LATENT')).toBe(false)
    expect(SlotTypes.isValidConnection('IMAGE', 'LATENT')).toBe(false)
  })

  it('pack details that fail the frontend checks are left out', () => {
    expect(PackMetadata.cnrId('comfy-core')).toBe('comfy-core')
    expect(PackMetadata.cnrId('has spaces')).toBeNull()
    expect(PackMetadata.cnrId('-leading-dash')).toBeNull()
    expect(PackMetadata.auxId('kijai/ComfyUI-KJNodes')).toBe('kijai/ComfyUI-KJNodes')
    expect(PackMetadata.auxId('just-a-name')).toBeNull()
    expect(PackMetadata.auxId('a/b/c')).toBeNull()
    expect(PackMetadata.version('v1.2.3')).toBe('1.2.3')
    expect(PackMetadata.version('1.0.2610300006')).toBe('1.0.2610300006')
    expect(PackMetadata.version('79a024a816d65c38bc73295fec47df9bcdf1fca5')).toBe('79a024a816d65c38bc73295fec47df9bcdf1fca5')
    expect(PackMetadata.version('unknown')).toBe('unknown')
    expect(PackMetadata.version('nightly')).toBeNull()
  })
})

describe('node definitions', () => {
  const generate = definitions((add) =>
    add('Generate', {
      required: [
        ['steps', spec('INT')],
        [
          'mode',
          spec('COMFY_DYNAMICCOMBO_V3', {
            options: [
              { key: 'on', inputs: { required: { temperature: spec('FLOAT', { default: 0.7 }) } } },
              { key: 'off', inputs: { required: {} } }
            ]
          })
        ],
        ['name', spec('STRING', { default: 'x', forceInput: true })],
        ['sampler', combo('euler', 'dpm')],
        ['flag', spec('BOOLEAN')]
      ],
      optional: [['image', spec('IMAGE')]],
      displayName: null
    })
  ).get('Generate')!

  it('keep the order and kind of each input', () => {
    expect(generate.inputs.map((i) => i.name)).toEqual(['steps', 'mode', 'name', 'sampler', 'flag', 'image'])
    expect(generate.defaultTitle).toBe('Generate') // a missing display name falls back to the class name
    expect(generate.input('sampler')?.type).toBe('COMBO')
    expect(generate.input('steps')?.isCoreWidget).toBe(true)
    expect(generate.input('name')?.isCoreWidget).toBe(false) // forceInput makes a socket of it
    expect(generate.input('image')?.isCoreWidget).toBe(false)
    expect(generate.input('image')?.isOptional).toBe(true)
  })

  it('widget defaults are the ones the desktop uses', () => {
    expect(generate.input('steps')?.widgetDefault()).toBe(0)
    expect(generate.input('sampler')?.widgetDefault()).toBe('euler')
    expect(generate.input('flag')?.widgetDefault()).toBe(false)
    expect(generate.input('image')?.widgetDefault()).toBeUndefined()
  })

  it('dynamic combo children belong to the selected option', () => {
    const on: Record<string, unknown> = { mode: 'on' }
    const off: Record<string, unknown> = { mode: 'off' }
    expect(generate.widget('mode.temperature', (n) => on[n])?.type).toBe('FLOAT')
    expect(generate.widget('mode.temperature', (n) => off[n])).toBeUndefined() // "off" has no temperature
    expect(generate.widget('steps.child', (n) => on[n])).toBeUndefined() // steps is not a dynamic combo
    expect(generate.widget('nothing', (n) => on[n])).toBeUndefined()
  })
})

describe('WorkflowForm and applyValues', () => {
  const sampler = definitions((add) => {
    add('Sampler', {
      required: [
        ['model', spec('MODEL')],
        ['seed', spec('INT', { min: 0, max: 100, control_after_generate: true })],
        ['cfg', spec('FLOAT', { min: 0.0, max: 10.0, step: 0.5 })],
        ['sampler', combo('euler', 'dpm', 'ddim')],
        ['text', spec('STRING', { multiline: true })],
        ['denoise', spec('BOOLEAN')]
      ]
    })
    add('Loader', { required: [['name', combo('a.safetensors', 'b.safetensors')]] })
  })

  const samplerWidgets = (seed = 5, control = 'increment'): Record<string, unknown> => ({
    seed,
    control_after_generate: control,
    cfg: 7.0,
    sampler: 'euler',
    text: 'hi',
    denoise: true
  })

  it('every unlinked widget of an active node is a field', () => {
    const wf = workflow((g) => {
      g.node(1, 'Loader', { outputs: [output('MODEL', 'MODEL')], widgets: { name: 'a.safetensors' } })
      g.node(2, 'Sampler', { inputs: [socket('model', 'MODEL', 1), widgetSocket('cfg', 'FLOAT', 3)], widgets: samplerWidgets(), title: 'My sampler' })
      g.node(3, 'Loader', { widgets: { name: 'b.safetensors' }, mode: 4 })
      g.node(4, 'Loader', { widgets: { name: 'b.safetensors' }, mode: 2 })
      g.link(1, 1, 0, 2, 0, 'MODEL')
      g.link(3, 9, 0, 2, 1, 'FLOAT')
    })
    const form = buildForm(wf, sampler)
    expect(form.sections.map((s) => s.title)).toEqual(['Loader', 'My sampler'])
    const fields = form.sections[1].fields
    // cfg is fed by a link; the control widget is not a field of its own
    expect(fields.map((f) => f.name)).toEqual(['seed', 'sampler', 'text', 'denoise'])
    expect(fields.map((f) => f.kind)).toEqual(['int', 'combo', 'multiline', 'boolean'])
    expect(fields[0].control).toEqual(widgetKey(null, '2', 'control_after_generate'))
    expect(fields[1].control).toBeNull()
    // the muted and the bypassed Loader are nodes of the form (they can be switched on) but have no fields
    expect(form.nodes.map((n) => [n.serverId, n.mode])).toEqual([['1', 0], ['2', 0], ['3', 4], ['4', 2]])
  })

  const promotedWorkflow = (positional: boolean) =>
    workflow((g) => {
      g.subgraph('inner', [['noise', 'INT']], [], (s) => {
        s.node(10, 'Sampler', { inputs: [widgetSocket('seed', 'INT', 50)], widgets: samplerWidgets(5, 'randomize') })
        s.link(50, -10, 0, 10, 0, 'INT')
      })
      const slots = [{ name: 'noise', type: 'INT', widget: { name: 'noise' }, link: null }]
      g.node(7, 'inner', positional ? { inputs: slots, positional: [42] } : { inputs: slots, widgets: { noise: 42 } })
    })

  it('values typed on a subgraph instance are fields with the inner definition', () => {
    const form = buildForm(promotedWorkflow(false), sampler)
    expect(form.sections.map((s) => s.title)).toEqual(['inner', 'inner › Sampler'])
    const promoted = form.sections[0].fields[0]
    expect(form.sections[0].fields).toHaveLength(1)
    expect(promoted.key).toEqual(widgetKey(null, '7', 'noise'))
    expect(promoted.kind).toBe('int')
    expect(promoted.control).toEqual(widgetKey('inner', '10', 'control_after_generate')) // the control mode lives on the inner widget
    expect(promoted.targetType).toBe('Sampler')
    expect(promoted.feeds).toEqual([{ path: ['10'], names: ['seed'] }])
    expect(form.sections[1].nodeIds).toEqual(['7:10'])
    expect(promoted.promoted).toBe(true)
    expect(form.sections[1].fields.map((f) => f.name)).not.toContain('seed') // the inner seed is fed from the instance
    expect(form.fieldFor('7:10', 'seed')).toBe(promoted)
  })

  it('a value on an instance that is only in the old list form is shown read-only', () => {
    const wf = promotedWorkflow(true)
    const promoted = buildForm(wf, sampler).sections[0].fields[0]
    expect(promoted.savedValue).toBe(42)
    expect(promoted.kind).toBe('readonly') // it cannot be written back by name, so it must not look editable
    expect(promoted.spec).toBeNull()
    expect(promoted.control).toBeNull() // and its seed must not be moved on after a run either
    // What made it unsafe to offer: writing it changes nothing in the file.
    expect(applyValues(wf.source, new Map([[fieldId(promoted.key), 7]]))).toEqual(wf.source)
  })

  it('edits go into both value lists and into the prompt', () => {
    const wf = workflow((g) => g.node(2, 'Sampler', { widgets: samplerWidgets() }))
    const edited = applyValues(wf.source, new Map([[fieldId(widgetKey(null, '2', 'sampler')), 'dpm']]))
    const node = (edited.nodes as Array<Record<string, unknown>>)[0]
    expect((node.widgets_values_named as Record<string, unknown>).sampler).toBe('dpm')
    expect((node.widgets_values as unknown[])[3]).toBe('dpm')
    expect(valueOf(parseWorkflow(edited), widgetKey(null, '2', 'sampler'))).toBe('dpm')
    const graph = promptOrFail(convert(parseWorkflow(edited), sampler))
    expect((inputsOf(graph, '2') as Record<string, unknown>).sampler).toBe('dpm')
    expect(applyValues(wf.source, new Map())).toBe(wf.source)
  })

  it('applyValues never changes its argument, in the root or in a subgraph, and ignores nodes that are not there', () => {
    const wf = promotedWorkflow(false)
    const source = deepFreeze(JSON.parse(JSON.stringify(wf.source)) as Record<string, unknown>)
    const edited = applyValues(
      source,
      new Map<string, unknown>([
        [fieldId(widgetKey(null, '7', 'noise')), 9],
        [fieldId(widgetKey('inner', '10', 'seed')), 77],
        [fieldId(widgetKey(null, '999', 'nothing')), 1],
        [fieldId({ graph: null, nodeId: '7', name: 'mode', kind: 'mode' }), 2]
      ])
    )
    expect(edited).not.toBe(source)
    const after = parseWorkflow(edited)
    expect(valueOf(after, widgetKey(null, '7', 'noise'))).toBe(9)
    expect(valueOf(after, widgetKey('inner', '10', 'seed'))).toBe(77)
    expect(valueOf(after, { graph: null, nodeId: '7', name: 'mode', kind: 'mode' })).toBe(2)
    expect(valueOf(parseWorkflow(source), widgetKey(null, '7', 'noise'))).toBe(42)
    expect(() => applyValues(source, new Map([['not a field id', 1]]))).toThrow()
  })

  it('field ids are stable text that parses back, also for names with a bar or a percent sign', () => {
    const key = widgetKey('inner', '10', 'control_after_generate')
    expect(fieldId(key)).toBe('inner|10|control_after_generate|widget')
    expect(fieldId(widgetKey(null, '7', 'noise'))).toBe('|7|noise|widget')
    for (const odd of [key, widgetKey(null, '7', 'noise'), widgetKey('a|b', '1', 'x%7Cy|z'), { graph: null, nodeId: '3', name: 'mode', kind: 'mode' as const }]) {
      expect(parseFieldId(fieldId(odd))).toEqual(odd)
    }
    expect(parseFieldId('no bars')).toBeNull()
    expect(parseFieldId('a|b|c|nope')).toBeNull()
  })

  it('a whole-number widget name hides the saved order, so no control is claimed and no positional slot is written', () => {
    const defsNumeric = definitions((add) => add('Odd', { required: [['seed', spec('INT', { control_after_generate: true })], ['1', spec('INT')]] }))
    const wf = parseWorkflow(
      JSON.parse(
        '{"nodes":[{"id":1,"type":"Odd","mode":0,"inputs":[],"outputs":[],"widgets_values":[5,"fixed",6],"widgets_values_named":{"seed":5,"control_after_generate":"fixed","1":6}}],"links":[]}'
      )
    )
    const fields = buildForm(wf, defsNumeric).fields
    expect(fields.map((f) => f.name).sort()).toEqual(['1', 'seed'])
    expect(fields.every((f) => f.control === null)).toBe(true)
    const edited = applyValues(wf.source, new Map([[fieldId(widgetKey(null, '1', 'seed')), 8]]))
    const node = (edited.nodes as Array<Record<string, unknown>>)[0]
    expect((node.widgets_values_named as Record<string, unknown>).seed).toBe(8)
    expect(node.widgets_values).toEqual([5, 'fixed', 6])
  })

  it('fields of positional-only nodes appear once nameWidgets has named them, and the prompt does not change', () => {
    const raw = workflow((g) => {
      g.node(1, 'Sampler', { positional: [5, 'randomize', 7.5, 'dpm', 'hi', true] })
      g.node(2, 'Loader', { positional: ['a.safetensors', 'b.safetensors'] }) // too many values: left alone
      g.node(3, 'Sampler', { positional: [5, 30] }) // does not fit: left alone
      g.node(4, 'Reroute', { positional: [1] })
    }).source
    expect(buildForm(parseWorkflow(raw), sampler).fields).toHaveLength(0)
    const frozen = deepFreeze(JSON.parse(JSON.stringify(raw)) as Record<string, unknown>)
    const named = nameWidgets(frozen, sampler)
    const nodes = named.nodes as Array<Record<string, unknown>>
    expect(nodes[0].widgets_values_named).toEqual({ seed: 5, control_after_generate: 'randomize', cfg: 7.5, sampler: 'dpm', text: 'hi', denoise: true })
    expect(nodes[0].widgets_values).toEqual([5, 'randomize', 7.5, 'dpm', 'hi', true])
    for (const index of [1, 2, 3]) expect('widgets_values_named' in nodes[index]).toBe(false)
    expect(frozen).toEqual(raw)
    const fields = buildForm(parseWorkflow(named), sampler).fields
    expect(fields.map((f) => f.name)).toEqual(['seed', 'cfg', 'sampler', 'text', 'denoise'])
    expect(fields[0].control).toEqual(widgetKey(null, '1', 'control_after_generate'))
    // Naming does not change what the converter sends for the node that could be named.
    const only = workflow((g) => g.node(1, 'Sampler', { positional: [5, 'randomize', 7.5, 'dpm', 'hi', true] })).source
    expect(promptOrFail(convert(parseWorkflow(nameWidgets(only, sampler)), sampler))).toEqual(promptOrFail(convert(parseWorkflow(only), sampler)))
    expect(() => nameWidgets({ '1': { class_type: 'X', inputs: {} } }, sampler)).toThrow(/API format/)
  })

  it('nameWidgets also names nodes inside subgraph definitions', () => {
    const raw = workflow((g) => {
      g.subgraph('sg', [], [], (s) => s.node(21, 'Sampler', { positional: [1, 'fixed', 2.5, 'euler', 't', false] }))
      g.node(7, 'sg')
    }).source
    const named = nameWidgets(deepFreeze(JSON.parse(JSON.stringify(raw))), sampler)
    const inner = ((named.definitions as Record<string, unknown>).subgraphs as Array<Record<string, unknown>>)[0].nodes as Array<Record<string, unknown>>
    expect(inner[0].widgets_values_named).toEqual({ seed: 1, control_after_generate: 'fixed', cfg: 2.5, sampler: 'euler', text: 't', denoise: false })
  })
})

describe('every field of every public case reaches the prompt', () => {
  const defs: NodeDefinitions = parseDefinitions(read('object_info.json') as Record<string, unknown>)
  const manifest = read('manifest.json') as { workflows: string[] }
  const options = { dynamic: 'keep' as const, now: () => new Date(2026, 0, 2, 3, 4, 5) }

  for (const name of manifest.workflows) {
    it(`${name}: each editable field changes the prompt, and only where it should`, () => {
      expect(checkForms(read('workflows', `${name}.json`) as Record<string, unknown>, defs, options)).toEqual([])
    })
  }
})
