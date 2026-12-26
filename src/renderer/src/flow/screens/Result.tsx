// Screen 7: the result. The best save and its scores, the test pictures, the saves compared, and how it went.
import { useMemo, useState } from 'react'
import { nextStep } from '@shared/flow/run'
import type { ItemView, RunId, RunView } from '@shared/flow/window'
import { useData, useItems, useRun, type SetDraft } from '../data'
import { go } from '../nav'
import { leftLine, spentTile, unreadText } from '../rent'
import type { Load } from '../workflow'
import { bestOf, bestScores, howItWent, saveLabel, savesCompared, scoreText, strengthLabel, testCells, testGrid, testSaves, triesCount, unscoredNote } from '../model'
import { Badge, PageHead, PanelCard, Seg, StatusLine, Stats } from '../ui/parts'
import * as I from '../ui/icons'
import { Loading } from './Loading'

const lower = (t: string): string => t.charAt(0).toLowerCase() + t.slice(1)

export function Result({ id, onDraft }: { id: RunId; onDraft: SetDraft }): React.JSX.Element {
  const run = useRun(id)
  const items = useItems(id, 'test', run.load.state === 'ready' ? run.load.data : null)
  if (run.load.state !== 'ready') return <Loading load={run.load} what="this run" back />
  return <ResultOf view={run.load.data} load={items.load} onDraft={onDraft} />
}

/** `load`: the pictures of the test. A workflow has a result once every step is done, also while its machine is still left. */
export function ResultOf({ view, load, onDraft }: { view: RunView; load: Load<ItemView[]>; onDraft: SetDraft }): React.JSX.Element {
  const tested = view.workflow.steps.some((s) => s.id === 'test')
  const over = view.shown === 'done' || (!view.lost && nextStep(view.workflow, view.state) === null)
  if (over ? tested && load.state === 'loading' : load.state !== 'ready') {
    return (
      <>
        <PageHead title={view.name} back={{ label: 'Back to the run', onClick: () => go({ page: 'run', id: view.id }) }} />
        {over ? <StatusLine tone="wait">Reading the test pictures…</StatusLine> : <StatusLine tone="wait">This workflow has not finished, so there is no result yet. <a href={`#/run/${view.id}`}>Back to the run</a>.</StatusLine>}
      </>
    )
  }
  return <Finished view={view} items={load.state === 'ready' ? load.data : []} tested={tested} error={tested && load.state === 'error' ? load.message : null} onDraft={onDraft} />
}

/** `error`: why the test pictures cannot be shown. The rest of the result is there all the same. */
function Finished({ view, items, tested, error, onDraft }: { view: RunView; items: ItemView[]; tested: boolean; error: string | null; onDraft: SetDraft }): React.JSX.Element {
  const { flow, fail } = useData()
  const cells = useMemo(() => testCells(items), [items])
  const best = bestOf(view.results.test?.summary)
  const saves = testSaves(cells)
  const [pick, setPick] = useState<string | null>(null)
  const save = pick ?? best?.save ?? saves[saves.length - 1] ?? null
  const grid = save ? testGrid(cells, save, best && best.save === save ? best.strength : null) : { prompts: [], rows: [] }
  const compared = savesCompared(cells)
  const scored = best !== null && compared.length > 0
  const sc = best ? bestScores(cells, best) : null
  const facts = howItWent(view, saves.length)
  const open = (what: Promise<string | null>): void => void what.then((no) => no && fail(no))
  const again = async (): Promise<void> => {
    const r = await flow.draftFrom(view.id)
    if ('error' in r) fail(r.error)
    else onDraft(r.ok.workflow)
  }
  const m = view.money
  const left = m && !view.alive ? leftLine(m, Date.now()) : null
  const unread = m ? unreadText(m) : null
  const spent = m ? spentTile(m) : null
  const bestRow = best ? cells.find((c) => c.save === best.save && c.strength === best.strength) : undefined
  return (
    <>
      <PageHead
        title={view.name}
        back={view.shown === 'done' ? { label: 'Back to Runs', onClick: () => go({ page: 'runs' }) } : { label: 'Back to the run', onClick: () => go({ page: 'run', id: view.id }) }}
        badge={<Badge icon={<I.Check className="rz-icon rz-icon-sm" aria-hidden />}>Finished</Badge>}
        actions={
          <>
            <button type="button" className="rz-btn rz-btn--secondary" onClick={() => open(flow.openFolder(view.id, null))}><I.FolderOpen className="rz-icon" aria-hidden />Open folder</button>
            {view.workflow.steps.some((s) => s.id === 'train') && <button type="button" className="rz-btn rz-btn--primary" onClick={() => open(flow.openInApp(view.id, 'train'))}><I.ExternalLink className="rz-icon" aria-hidden />Open in RulZ AI Trainer</button>}
          </>
        }
      />
      <PanelCard>
        <div className="fl-win">
          {bestRow ? <img className="fl-win__img" src={bestRow.item.thumb} alt={`A test picture of the best save, ${saveLabel(best!.save)} at strength ${strengthLabel(best!.strength)}`} /> : null}
          <div className="fl-band__t fl-band__t--win">
            {best ? (
              <>
                <h2>Best: {lower(saveLabel(best.save))} at strength {strengthLabel(best.strength)}</h2>
                <p>The highest combined score of {triesCount(cells)} tries.</p>
              </>
            ) : (
              <>
                <h2>{!tested ? 'All steps are done' : error !== null ? 'The test is done' : 'The test pictures are ready'}</h2>
                <p>{tested ? unscoredNote(view.workflow) : 'This workflow has no test, so there are no test pictures.'}</p>
              </>
            )}
          </div>
          {((scored && best) || spent) && (
            <div className={spent && scored ? 'fl-win__four' : 'fl-win__stats'}><Stats items={[
              ...(scored && best ? [
              { icon: <I.Trophy className="rz-icon" aria-hidden />, tint: 'teal' as const, label: 'Combined', value: scoreText(best.score) },
              { icon: <I.Gauge className="rz-icon" aria-hidden />, tint: 'blue' as const, label: 'Face', value: scoreText(sc?.face ?? null) },
              { icon: <I.Layers className="rz-icon" aria-hidden />, tint: 'violet' as const, label: 'Body', value: scoreText(sc?.body ?? null) }
              ] : []),
              ...(spent ? [{ icon: <I.DollarSign className="rz-icon" aria-hidden />, tint: 'orange' as const, label: 'Spent', ...spent }] : [])
            ]} /></div>
          )}
        </div>
        {error !== null && <StatusLine tone="error">The test pictures cannot be shown. {error}</StatusLine>}
        {left && (
          <StatusLine tone={left.tone} button={left.rentals && !unread ? <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => open(flow.openRentals())}><I.Server className="rz-icon" aria-hidden />Open Rentals</button> : undefined}>{left.text}</StatusLine>
        )}
        {unread && <StatusLine tone="warn" button={<button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => open(flow.openRentals())}><I.Server className="rz-icon" aria-hidden />Open Rentals</button>}>{unread}</StatusLine>}
      </PanelCard>

      {cells.length > 0 && (
        <PanelCard title={`Test pictures, ${save ? saveLabel(save).toLowerCase() : ''}`} id="test-pictures">
          {saves.length > 1 && (
            <div>
              <Seg label="Save" value={save ?? ''} onChange={setPick} options={saves.map((s) => ({ value: s, label: saveLabel(s) }))} />
            </div>
          )}
          <div className="rz-tests" tabIndex={0} role="region" aria-label="Test pictures">
            <table>
              <thead>
                <tr>
                  <th scope="col">Strength</th>
                  {grid.prompts.map((p) => <th scope="col" key={p}>{p}</th>)}
                </tr>
              </thead>
              <tbody>
                {grid.rows.map((r) => (
                  <tr key={r.strength} data-best={r.best}>
                    <th scope="row">{r.label}{r.best && <><br />Best</>}</th>
                    {r.cells.map((c, i) => <td key={i}>{c ? <img className="rz-tests__img" src={c.thumb} alt={`${r.label}, ${grid.prompts[i]}`} loading="lazy" /> : null}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </PanelCard>
      )}

      <div className="fl-two">
        {scored && (
          <PanelCard title="Saves compared" id="saves-compared">
            <div className="fl-scroll" tabIndex={0} role="region" aria-label="Saves compared">
              <table className="fl-table">
                <thead><tr><th scope="col">Save</th><th scope="col">Best strength</th><th scope="col">Face</th><th scope="col">Body</th><th scope="col">Combined</th></tr></thead>
                <tbody>
                  {compared.map((c) => (
                    <tr key={c.save} data-win={best?.save === c.save}>
                      <td>{c.label}</td><td>{strengthLabel(c.strength)}</td><td>{scoreText(c.face)}</td><td>{scoreText(c.body)}</td><td>{scoreText(c.combined)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </PanelCard>
        )}
        <PanelCard title="How it went" id="how-it-went">
          {facts.length > 0 && (
            <dl className="fl-facts">
              {facts.map((f, i) => <div key={i} className="fl-facts__row"><dt>{f.label}</dt><dd>{f.text}</dd></div>)}
            </dl>
          )}
          <div className="fl-row">
            <button type="button" className="rz-btn rz-btn--secondary" onClick={() => void again()}><I.RotateCcw className="rz-icon" aria-hidden />Use these settings again</button>
          </div>
        </PanelCard>
      </div>
    </>
  )
}
