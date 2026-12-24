import { FastForward, X } from 'lucide-react'
import { useState } from 'react'
import type { ChatMessage, TokenAlt } from '@shared/types'
import { cn } from '../../lib/format'
import { formatProb, joinTokens, probBand, probSummary, showToken, tokensStart } from '../../lib/tokenProbs'
import { isChatBusy, isPoolChat, useChat } from '../../stores/chat'
import { IconButton } from '../ui'

// Sure tokens stay plain; the less likely a pick was, the stronger its highlight.
const BAND_CLASS = ['', 'bg-warn/10', 'bg-warn/25', 'bg-danger-bg text-danger-text'] as const

/** A reply drawn token by token, shaded by how likely each pick was; a click shows the other picks and can go on from one. */
export function TokenProbsView({ message }: { message: ChatMessage }) {
  const tokens = message.tokenProbs ?? []
  const [sel, setSel] = useState<number | null>(null)
  const busy = useChat(isChatBusy)
  const poolOwned = useChat((s) => isPoolChat(s, s.current?.id))
  const continueFromPick = useChat((s) => s.continueFromPick)
  const start = tokensStart(message.content, tokens)
  const before = start !== null ? message.content.slice(0, start) : ''
  const { unsure, mean } = probSummary(tokens)
  const picked = sel !== null ? tokens[sel] : undefined
  const choices: TokenAlt[] = picked ? [{ t: picked.t, p: picked.p }, ...(picked.alts ?? [])].sort((a, b) => b.p - a.p) : []

  return (
    <div className="space-y-2">
      <div className="text-[11px] text-faint">
        {tokens.length.toLocaleString()} tokens, {Math.round(mean * 100)} % likely on average, {unsure.toLocaleString()} picked at under 50 %.
        {start === null && ' The reply was changed after it was written, so the tokens show the model’s own text.'}
        {start !== null && start > 0 && ' The start of the reply has no probabilities (it was written without them).'}
      </div>
      <div data-find="content" className="rounded-lg border border-border bg-panel px-3 py-2 font-mono text-[12.5px] leading-6 whitespace-pre-wrap">
        {before && <span className="text-faint">{before}</span>}
        {tokens.map((t, i) => (
          <span
            key={i}
            role="button"
            tabIndex={-1}
            title={formatProb(t.p)}
            onClick={() => setSel(sel === i ? null : i)}
            className={cn('cursor-pointer rounded-sm hover:outline hover:outline-1 hover:outline-accent/60', BAND_CLASS[probBand(t.p)], sel === i && 'outline outline-1 outline-accent')}
          >
            {t.t}
          </span>
        ))}
      </div>
      {picked && sel !== null && (
        <div className="rounded-lg border border-border bg-panel-2 p-2 text-xs">
          <div className="mb-1 flex items-center justify-between text-muted">
            <span>
              Token {(sel + 1).toLocaleString()}: the model picked <span className="font-mono text-text">{showToken(picked.t)}</span>
            </span>
            <IconButton size="sm" label="Close" onClick={() => setSel(null)}>
              <X size={13} />
            </IconButton>
          </div>
          {choices.length < 2 && <div className="text-faint">No other picks were sent for this token.</div>}
          <table className="w-full">
            <tbody>
              {choices.map((c) => (
                <tr key={c.t} className={cn(c.t === picked.t && 'text-accent-text')}>
                  <td className="w-full py-0.5 font-mono">{showToken(c.t)}</td>
                  <td className="px-2 text-right tabular-nums">{formatProb(c.p)}</td>
                  <td className="w-40">
                    <div className="h-1.5 rounded-full bg-subtle">
                      <div className="h-1.5 rounded-full bg-accent" style={{ width: `${Math.max(1, Math.round(c.p * 100))}%` }} />
                    </div>
                  </td>
                  <td className="pl-1">
                    {c.t !== picked.t && (
                      <IconButton
                        size="sm"
                        label="Go on from this token (in a new branch)"
                        disabled={busy || poolOwned || start === null}
                        onClick={() => void continueFromPick(message.id, sel, c)}
                      >
                        <FastForward size={13} />
                      </IconButton>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-1 text-faint">
            Text so far: <span className="font-mono">…{showToken(joinTokens(tokens.slice(Math.max(0, sel - 8), sel)))}</span>
          </div>
        </div>
      )}
    </div>
  )
}
