import { useEffect, useState } from 'react'
import { WEB_PROVIDER_LABELS, type WebSearchProvider, type WebToolSettings } from '@shared/web'
import { errorMessage, invoke } from '../../lib/api'
import { useApp } from '../../stores/app'
import { Button, Field, Input, Select, Switch } from '../ui'

/** Settings for the built-in web_search and fetch_url tools (0.77.0). */
export function WebToolsSection() {
  const settings = useApp((s) => s.settings)
  const update = useApp((s) => s.updateSettings)
  const [hasKey, setHasKey] = useState(false)
  const [key, setKey] = useState('')
  const [test, setTest] = useState<string | null>(null)
  const [testing, setTesting] = useState(false)
  useEffect(() => void invoke('web:hasBraveKey').then(setHasKey, () => undefined), [])
  if (!settings) return null
  const web = settings.web
  const set = (patch: Partial<WebToolSettings>): void => void update({ web: { ...web, ...patch } })
  const runTest = async (): Promise<void> => {
    setTesting(true)
    setTest(null)
    try {
      const r = await invoke('web:test', 'llama.cpp')
      setTest(r.ok ? (r.count ? `Works: ${r.count} results, the first "${r.first}".` : 'It answered, but with no results.') : `Failed: ${r.error}`)
    } catch (e) {
      setTest(`Failed: ${errorMessage(e)}`)
    } finally {
      setTesting(false)
    }
  }
  return (
    <>
      <Field
        inline
        label="Let models search the web and read pages"
        hint="Adds web_search and fetch_url to the chat's tools (Let the model use tools must be on too). They send your model's queries to the search service and open the pages it picks, and each call asks first unless you allowed the tool."
      >
        <Switch checked={web.enabled} onCheckedChange={(v) => set({ enabled: v })} />
      </Field>
      {web.enabled && (
        <>
          <Field label="Search with">
            <Select value={web.provider} onChange={(e) => set({ provider: e.target.value as WebSearchProvider })}>
              {(Object.keys(WEB_PROVIDER_LABELS) as WebSearchProvider[]).map((p) => (
                <option key={p} value={p}>
                  {WEB_PROVIDER_LABELS[p]}
                </option>
              ))}
            </Select>
          </Field>
          {web.provider === 'brave' && (
            <Field label="Brave Search API key" hint={hasKey ? 'A key is saved (encrypted on this PC). Type a new one to replace it.' : 'Saved encrypted on this PC. Get one at api.search.brave.com.'}>
              <div className="flex gap-2">
                <Input type="password" value={key} placeholder={hasKey ? '••••••••' : 'Key'} onChange={(e) => setKey(e.target.value)} />
                <Button
                  disabled={!key.trim()}
                  onClick={async () => {
                    try {
                      setHasKey(await invoke('web:setBraveKey', key))
                      setKey('')
                    } catch (e) {
                      setTest(`Could not save the key: ${errorMessage(e)}`)
                    }
                  }}
                >
                  Save
                </Button>
                {hasKey && (
                  <Button variant="ghost" onClick={async () => setHasKey(await invoke('web:setBraveKey', ''))}>
                    Remove
                  </Button>
                )}
              </div>
            </Field>
          )}
          {web.provider === 'searxng' && (
            <Field label="SearXNG address" hint='For example http://localhost:8888. Its settings.yml must list "json" under search.formats.'>
              <Input defaultValue={web.searxngUrl} placeholder="http://localhost:8888" onBlur={(e) => e.target.value !== web.searxngUrl && set({ searxngUrl: e.target.value.trim() })} />
            </Field>
          )}
          <Field inline label="Let fetch_url open addresses on this PC or the local network" hint="Off: a page on localhost, 192.168.x.x and the like is refused, so a model cannot reach your own services.">
            <Switch checked={web.allowLocal} onCheckedChange={(v) => set({ allowLocal: v })} />
          </Field>
          <div className="flex items-center gap-2">
            <Button size="sm" disabled={testing} onClick={() => void runTest()}>
              {testing ? 'Searching…' : 'Test search'}
            </Button>
            {test && <span className="text-xs text-muted">{test}</span>}
          </div>
        </>
      )}
    </>
  )
}
