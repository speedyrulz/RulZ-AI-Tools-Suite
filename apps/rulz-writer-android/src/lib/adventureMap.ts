import type { Adventure, AdventureNode } from '@shared/adventure'

export interface MapRow {
  node: AdventureNode
  depth: number
  inPath: boolean
}

/**
 * The Map sheet's rows, root first, children after their parent in the order `childrenOf` uses
 * (createdAt, then id). Built with one pass over the nodes instead of one scan per node.
 */
export function mapRows(adventure: Adventure, path: AdventureNode[]): MapRow[] {
  const root = adventure.rootId ? adventure.nodes[adventure.rootId] : undefined
  if (!root) return []
  const children = new Map<string, AdventureNode[]>()
  for (const node of Object.values(adventure.nodes)) {
    if (node.parentId === null) continue
    const list = children.get(node.parentId)
    if (list) list.push(node)
    else children.set(node.parentId, [node])
  }
  for (const list of children.values()) list.sort((a, b) => a.createdAt - b.createdAt || a.id.localeCompare(b.id))
  const onPath = new Set(path.map((item) => item.id))
  const rows: MapRow[] = []
  const seen = new Set<string>()
  const stack: { node: AdventureNode, depth: number }[] = [{ node: root, depth: 0 }]
  while (stack.length) {
    const { node, depth } = stack.pop()!
    if (seen.has(node.id)) continue
    seen.add(node.id)
    rows.push({ node, depth, inPath: onPath.has(node.id) })
    const list = children.get(node.id) ?? []
    for (let i = list.length - 1; i >= 0; i--) stack.push({ node: list[i], depth: depth + 1 })
  }
  return rows
}
