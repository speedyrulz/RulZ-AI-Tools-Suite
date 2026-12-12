// The help texts drawn as React elements from helpMarkdown's tree: text is always a text node, never HTML.
import { Fragment, type ReactNode } from 'react'
import { helpHash, openSetting, openTopic } from './helpStore'
import { parseMarkdown, type Block, type Inline } from './markdownModel'

function plainClick(e: React.MouseEvent): boolean {
  return !(e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey)
}

function Inlines({ list }: { list: Inline[] }): ReactNode {
  return (
    <>
      {list.map((x, i) => {
        switch (x.t) {
          case 'text':
            return <Fragment key={i}>{x.v}</Fragment>
          case 'code':
            return <code key={i} className="hp-code">{x.v}</code>
          case 'bold':
            return <strong key={i}><Inlines list={x.c} /></strong>
          case 'em':
            return <em key={i}><Inlines list={x.c} /></em>
          case 'topic':
            return (
              <a key={i} className="rz-link hp-link" href={helpHash({ kind: 'topic', id: x.id })} onClick={(e) => { if (plainClick(e)) { e.preventDefault(); openTopic(x.id) } }}>
                <Inlines list={x.c} />
              </a>
            )
          case 'setting':
            return (
              <a key={i} className="rz-link hp-link" href={helpHash({ kind: 'setting', key: x.key })} onClick={(e) => { if (plainClick(e)) { e.preventDefault(); openSetting(x.key) } }}>
                <Inlines list={x.c} />
              </a>
            )
          case 'url':
            return <a key={i} className="rz-link" href={x.href} target="_blank" rel="noopener noreferrer"><Inlines list={x.c} /></a>
        }
      })}
    </>
  )
}

function Blocks({ list }: { list: Block[] }): ReactNode {
  return (
    <>
      {list.map((b, i) => {
        switch (b.t) {
          case 'h': {
            const H = (b.level <= 2 ? 'h3' : b.level === 3 ? 'h4' : 'h5') as 'h3'
            return <H key={i} className="hp-h"><Inlines list={b.c} /></H>
          }
          case 'p':
            return <p key={i}><Inlines list={b.c} /></p>
          case 'code':
            return <pre key={i} className="hp-pre"><code>{b.v}</code></pre>
          case 'ul':
          case 'ol': {
            const L = b.t
            return (
              <L key={i} className="hp-list">
                {b.items.map((it, n) => (
                  <li key={n}>
                    <Inlines list={it.c} />
                    {it.sub && <Blocks list={[it.sub]} />}
                  </li>
                ))}
              </L>
            )
          }
          case 'table':
            return (
              <div key={i} className="hp-tablewrap" tabIndex={0} role="region" aria-label="Table">
                <table className="hp-table">
                  <thead><tr>{b.head.map((c, n) => <th key={n} scope="col"><Inlines list={c} /></th>)}</tr></thead>
                  <tbody>{b.rows.map((r, n) => <tr key={n}>{r.map((c, m) => <td key={m}><Inlines list={c} /></td>)}</tr>)}</tbody>
                </table>
              </div>
            )
        }
      })}
    </>
  )
}

export function HelpMarkdown({ text }: { text: string }) {
  return <div className="hp-md"><Blocks list={parseMarkdown(text)} /></div>
}
