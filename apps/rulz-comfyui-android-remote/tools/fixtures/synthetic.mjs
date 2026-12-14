// Hand-written workflows that exercise the conversion rules one at a time, using only node classes
// that ship with ComfyUI. generate.mjs loads each one into the real frontend, then stores the
// workflow as the frontend would save it and the prompt the frontend builds for it. Those pairs are
// committed (fixtures/synthetic), so the converter is checked against real frontend behaviour even
// without access to a private workflow library.
//
// Keep values free of anything personal: model and image names here are placeholders.

const SG_ENCODE = '00000000-0000-4000-8000-0000000000a1'
const SG_INVERT = '00000000-0000-4000-8000-0000000000a2'
const SG_OUTER = '00000000-0000-4000-8000-0000000000a3'

const ALWAYS = 0
const MUTED = 2
const BYPASSED = 4

/**
 * A node. `inputs` are [name, type] for a socket or [name, type, 'widget'] for a widget's socket;
 * only inputs that get a link need listing, the frontend adds the rest. `values` is the old
 * positional widget list, which the frontend turns into named values when it loads the file.
 */
function node(id, type, { inputs = [], outputs = [], values, mode = ALWAYS, title, properties = {} } = {}) {
  return {
    id,
    type,
    pos: [(id % 10) * 280, Math.floor(id / 10) * 320],
    size: [240, 120],
    flags: {},
    order: 0,
    mode,
    inputs: inputs.map(([name, slotType, widget]) => ({
      name,
      type: slotType,
      link: null,
      ...(widget ? { widget: { name } } : {}),
    })),
    outputs: outputs.map(([name, slotType, widget]) => ({
      name,
      type: slotType,
      links: [],
      ...(widget ? { widget: { name: widget } } : {}),
    })),
    properties,
    ...(title ? { title } : {}),
    ...(values ? { widgets_values: values } : {}),
  }
}

/** Connects nodes. Each wire is [from node, output slot, to node, input name]. */
function connect(nodes, wires, firstLinkId, { asObjects }) {
  const byId = new Map(nodes.map((n) => [n.id, n]))
  return wires.map(([from, fromSlot, to, input], index) => {
    const id = firstLinkId + index
    const origin = byId.get(from)
    const target = byId.get(to)
    let type = '*'
    let toSlot = input
    if (origin) {
      type = origin.outputs[fromSlot].type
      origin.outputs[fromSlot].links.push(id)
    }
    if (target) {
      toSlot = target.inputs.findIndex((slot) => slot.name === input)
      if (toSlot < 0) throw new Error(`Node ${to} has no input "${input}"`)
      target.inputs[toSlot].link = id
      if (!origin) type = target.inputs[toSlot].type
    }
    return asObjects
      ? { id, origin_id: from, origin_slot: fromSlot, target_id: to, target_slot: toSlot, type }
      : [id, from, fromSlot, to, toSlot, type]
  })
}

/** A subgraph definition. Wire from -10 (slot = input index) and to -20 (input name = output index). */
function subgraph(id, name, { inputs, outputs, nodes, wires, firstLinkId }) {
  const links = connect(nodes, wires, firstLinkId, { asObjects: true })
  const port = (prefix) => ([portName, type], index) => ({
    id: `${id.slice(0, -4)}${prefix}${String(index).padStart(3, '0')}`,
    name: portName,
    type,
    linkIds: links
      .filter((l) => (prefix === 'b' ? l.origin_id === -10 && l.origin_slot === index : l.target_id === -20 && l.target_slot === index))
      .map((l) => l.id),
    pos: [prefix === 'b' ? 100 : 900, 100 + index * 20],
  })
  return {
    id,
    version: 1,
    state: { lastGroupId: 0, lastNodeId: Math.max(...nodes.map((n) => n.id)), lastLinkId: firstLinkId + links.length, lastRerouteId: 0 },
    revision: 0,
    config: {},
    name,
    inputNode: { id: -10, bounding: [0, 80, 120, 40 + inputs.length * 20] },
    outputNode: { id: -20, bounding: [880, 80, 120, 40 + outputs.length * 20] },
    inputs: inputs.map(port('b')),
    outputs: outputs.map(port('c')),
    widgets: [],
    nodes,
    groups: [],
    links,
    extra: {},
  }
}

let workflowCount = 0

function workflow(nodes, wires, subgraphs = []) {
  const links = connect(nodes, wires, 1, { asObjects: false })
  workflowCount++
  return {
    id: `00000000-0000-4000-8000-${String(workflowCount).padStart(12, '0')}`,
    revision: 0,
    last_node_id: Math.max(...nodes.map((n) => n.id)),
    last_link_id: links.length,
    nodes,
    links,
    groups: [],
    definitions: { subgraphs },
    config: {},
    extra: {},
    version: 0.4,
  }
}

// Shorthand for the node classes used below.
const checkpoint = (id) =>
  node(id, 'CheckpointLoaderSimple', { outputs: [['MODEL', 'MODEL'], ['CLIP', 'CLIP'], ['VAE', 'VAE']], values: ['model.safetensors'] })
const encode = (id, text, extra = {}) =>
  node(id, 'CLIPTextEncode', { inputs: [['clip', 'CLIP'], ['text', 'STRING', 'widget']], outputs: [['CONDITIONING', 'CONDITIONING']], values: [text], ...extra })
const sampler = (id, inputs, seed = 5) =>
  node(id, 'KSampler', { inputs, outputs: [['LATENT', 'LATENT']], values: [seed, 'randomize', 20, 7.5, 'euler', 'normal', 1] })
const loadImage = (id) => node(id, 'LoadImage', { outputs: [['IMAGE', 'IMAGE'], ['MASK', 'MASK']], values: ['example.png', 'image'] })
const invert = (id, mode = ALWAYS) => node(id, 'ImageInvert', { inputs: [['image', 'IMAGE']], outputs: [['IMAGE', 'IMAGE']], mode })
const preview = (id) => node(id, 'PreviewImage', { inputs: [['images', 'IMAGE']] })
const text = (id, value, mode = ALWAYS) => node(id, 'PrimitiveStringMultiline', { outputs: [['STRING', 'STRING']], values: [value], mode })
const reroute = (id) => node(id, 'Reroute', { inputs: [['', '*']], outputs: [['', '*']], properties: { showOutputText: false, horizontal: false } })
const instance = (id, type, inputs, outputs, extra = {}) => node(id, type, { inputs, outputs, ...extra })

const encodeSubgraph = () =>
  subgraph(SG_ENCODE, 'Encode', {
    inputs: [['clip', 'CLIP'], ['text', 'STRING']],
    outputs: [['CONDITIONING', 'CONDITIONING']],
    nodes: [encode(21, 'inner text')],
    wires: [[-10, 0, 21, 'clip'], [-10, 1, 21, 'text'], [21, 0, -20, 0]],
    firstLinkId: 101,
  })

const invertSubgraph = () =>
  subgraph(SG_INVERT, 'Invert and preview', {
    inputs: [['image', 'IMAGE']],
    outputs: [['IMAGE', 'IMAGE']],
    nodes: [invert(31), preview(32)],
    wires: [[-10, 0, 31, 'image'], [31, 0, -20, 0], [31, 0, 32, 'images']],
    firstLinkId: 201,
  })

const imagePorts = [[['image', 'IMAGE']], [['IMAGE', 'IMAGE']]]

export const syntheticWorkflows = [
  {
    // Widgets, links, a renamed node, a note, comment stripping and a one-option choice in a prompt,
    // and %Node.widget% placeholders in a file name prefix.
    name: 'basic',
    graph: workflow(
      [
        checkpoint(1),
        encode(2, 'photo of a {cat} /* block */ on a \\{mat\\} // trailing note', { title: 'Positive' }),
        encode(3, 'blurry'),
        node(4, 'EmptyLatentImage', { outputs: [['LATENT', 'LATENT']], values: [512, 768, 1] }),
        sampler(5, [['model', 'MODEL'], ['positive', 'CONDITIONING'], ['negative', 'CONDITIONING'], ['latent_image', 'LATENT']], 123456789012345),
        node(6, 'VAEDecode', { inputs: [['samples', 'LATENT'], ['vae', 'VAE']], outputs: [['IMAGE', 'IMAGE']] }),
        node(7, 'SaveImage', { inputs: [['images', 'IMAGE']], values: ['%KSampler.seed%_%EmptyLatentImage.width%_%Positive.text%_%width%'] }),
        node(8, 'Note', { values: ['A note is not part of the prompt.'] }),
      ],
      [[1, 1, 2, 'clip'], [1, 1, 3, 'clip'], [1, 0, 5, 'model'], [2, 0, 5, 'positive'], [3, 0, 5, 'negative'], [4, 0, 5, 'latent_image'], [5, 0, 6, 'samples'], [1, 2, 6, 'vae'], [6, 0, 7, 'images']],
    ),
  },
  {
    // Bypass: a chain, an unconnected input opposite the output, no input of a suitable type, a
    // bypassed node feeding a widget, and a bypassed node whose opposite input is connected.
    name: 'bypass',
    graph: workflow(
      [
        loadImage(1),
        node(2, 'ImageScale', { inputs: [['image', 'IMAGE']], outputs: [['IMAGE', 'IMAGE']], values: ['nearest-exact', 512, 512, 'disabled'], mode: BYPASSED }),
        invert(3, BYPASSED),
        preview(4),
        node(5, 'ImageBlend', { inputs: [['image1', 'IMAGE'], ['image2', 'IMAGE']], outputs: [['IMAGE', 'IMAGE']], values: [0.5, 'normal'], mode: BYPASSED }),
        preview(6),
        node(7, 'VAEEncode', { inputs: [['pixels', 'IMAGE'], ['vae', 'VAE']], outputs: [['LATENT', 'LATENT']], mode: BYPASSED }),
        node(8, 'VAEDecode', { inputs: [['samples', 'LATENT'], ['vae', 'VAE']], outputs: [['IMAGE', 'IMAGE']] }),
        preview(9),
        text(10, 'from the bypassed text node', BYPASSED),
        encode(11, 'own text'),
        node(12, 'ImageBlend', { inputs: [['image1', 'IMAGE'], ['image2', 'IMAGE']], outputs: [['IMAGE', 'IMAGE']], values: [0.5, 'normal'], mode: BYPASSED }),
        preview(13),
      ],
      [[1, 0, 2, 'image'], [2, 0, 3, 'image'], [3, 0, 4, 'images'], [1, 0, 5, 'image2'], [5, 0, 6, 'images'], [1, 0, 7, 'pixels'], [7, 0, 8, 'samples'], [8, 0, 9, 'images'], [10, 0, 11, 'text'], [1, 0, 12, 'image1'], [3, 0, 12, 'image2'], [12, 0, 13, 'images']],
    ),
  },
  {
    // Mute: nodes after a muted node lose that input; a widget keeps its own value.
    name: 'mute',
    graph: workflow(
      [loadImage(1), invert(2, MUTED), preview(3), text(4, 'from the muted text node', MUTED), encode(5, 'own text'), invert(6), preview(7)],
      [[1, 0, 2, 'image'], [2, 0, 3, 'images'], [4, 0, 5, 'text'], [1, 0, 6, 'image'], [6, 0, 7, 'images']],
    ),
  },
  {
    // Reroutes are followed to their source; one with nothing behind it gives nothing.
    name: 'reroute',
    graph: workflow(
      [loadImage(1), reroute(2), reroute(3), preview(4), reroute(5), preview(6)],
      [[1, 0, 2, ''], [2, 0, 3, ''], [3, 0, 4, 'images'], [5, 0, 6, 'images']],
    ),
  },
  {
    // The legacy primitive node copies its value into the widget it is wired to.
    name: 'legacy-primitive',
    graph: workflow(
      [
        node(1, 'PrimitiveNode', { outputs: [['INT', 'INT', 'seed']], values: [987654321, 'fixed'], properties: { 'Run widget replace on values': false } }),
        sampler(2, [['seed', 'INT', 'widget']]),
      ],
      [[1, 0, 2, 'seed']],
    ),
  },
  {
    // Subgraph instances: a connected input, a value typed on the instance, a widget input wired
    // from outside, and two instances of one definition.
    name: 'subgraph',
    graph: workflow(
      [
        checkpoint(1),
        instance(7, SG_ENCODE, [['clip', 'CLIP'], ['text', 'STRING', 'widget']], [['CONDITIONING', 'CONDITIONING']], { values: ['a castle'] }),
        instance(8, SG_ENCODE, [['clip', 'CLIP'], ['text', 'STRING', 'widget']], [['CONDITIONING', 'CONDITIONING']], { values: ['ugly {a|a}'] }),
        instance(9, SG_ENCODE, [['clip', 'CLIP'], ['text', 'STRING', 'widget']], [['CONDITIONING', 'CONDITIONING']], { values: ['replaced by the link'] }),
        text(10, 'text from outside'),
        sampler(5, [['model', 'MODEL'], ['positive', 'CONDITIONING'], ['negative', 'CONDITIONING']]),
      ],
      [[1, 1, 7, 'clip'], [1, 1, 8, 'clip'], [1, 1, 9, 'clip'], [10, 0, 9, 'text'], [7, 0, 5, 'positive'], [8, 0, 5, 'negative'], [1, 0, 5, 'model']],
      [encodeSubgraph()],
    ),
  },
  {
    // A subgraph inside a subgraph, and an instance that is bypassed inside its parent.
    name: 'nested-subgraph',
    graph: workflow(
      [loadImage(1), instance(7, SG_OUTER, ...imagePorts), preview(4)],
      [[1, 0, 7, 'image'], [7, 0, 4, 'images']],
      [
        invertSubgraph(),
        subgraph(SG_OUTER, 'Outer', {
          inputs: [['image', 'IMAGE']],
          outputs: [['IMAGE', 'IMAGE']],
          nodes: [instance(41, SG_INVERT, ...imagePorts), instance(42, SG_INVERT, ...imagePorts, { mode: BYPASSED }), invert(43)],
          wires: [[-10, 0, 41, 'image'], [41, 0, 42, 'image'], [42, 0, 43, 'image'], [43, 0, -20, 0]],
          firstLinkId: 301,
        }),
      ],
    ),
  },
  {
    // Instances that are bypassed or muted at the top level.
    name: 'inactive-subgraph',
    graph: workflow(
      [loadImage(1), instance(7, SG_INVERT, ...imagePorts, { mode: BYPASSED }), preview(4), instance(8, SG_INVERT, ...imagePorts, { mode: MUTED }), preview(5)],
      [[1, 0, 7, 'image'], [7, 0, 4, 'images'], [1, 0, 8, 'image'], [8, 0, 5, 'images']],
      [invertSubgraph()],
    ),
  },
]
