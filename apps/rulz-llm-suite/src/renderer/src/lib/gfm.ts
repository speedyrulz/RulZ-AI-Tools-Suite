import remarkGfm from 'remark-gfm'

/** No e-mail address is longer than this (the limit is 320). Beyond it the search for addresses gets slow. */
const MAX_ADDRESS_RUN = 1000

interface TextNode {
  type: string
  value?: string
  children?: TextNode[]
}
type Transform = (this: unknown, tree: TextNode) => unknown
interface Extension {
  transforms?: Transform[]
}

/** Whether some text (not code, which is no text node) has a very long run of the characters an e-mail address can have. */
function hasLongRun(node: TextNode): boolean {
  if (node.type === 'text') return (node.value ?? '').match(/[-.\w+]+/g)?.some((run) => run.length > MAX_ADDRESS_RUN) ?? false
  return node.children?.some(hasLongRun) ?? false
}

/**
 * remark-gfm, but without its last look for web and e-mail addresses when the text has such a run. That look starts
 * again after every dot and dash, so a looping model's "......" or "------" took seconds at every update of the window.
 * Tables, strikethrough and nearly all links don't need it: the parser itself finds those.
 */
export function gfm(this: unknown): void {
  const processor = this as { data(): { fromMarkdownExtensions?: (Extension | Extension[])[] } }
  const extensions = (processor.data().fromMarkdownExtensions ??= [])
  const own = extensions.length
  ;(remarkGfm as (this: unknown) => void).call(processor)
  const guard = (e: Extension): Extension =>
    e.transforms
      ? {
          ...e,
          transforms: e.transforms.map(
            (transform): Transform =>
              function (tree) {
                return hasLongRun(tree) ? undefined : transform.call(this, tree)
              }
          )
        }
      : e
  for (let i = own; i < extensions.length; i++) {
    const e = extensions[i]
    extensions[i] = Array.isArray(e) ? e.map(guard) : guard(e)
  }
}
