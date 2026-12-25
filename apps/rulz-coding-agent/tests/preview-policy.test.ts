// The rules of the preview window, without Electron: which addresses, requests and files a page may have, and which
// errors are the app's own.
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
  PileWatch,
  ClickGate,
  externalUrl,
  FILE_PAGE_POLICY,
  fileApp,
  fileHeaders,
  findProjectFile,
  isAppUrl,
  isFrameUrl,
  isPrivatePath,
  isStranger,
  mayRequest,
  ownerInput,
  plainLine,
  plainText,
  previewPartition,
  previewTitle,
  ProblemList,
  rangeOf,
  refusedProblem,
  requestProblem,
  scriptProblem,
  serverApp,
  type PreviewApp
} from '../src/main/project/previewPolicy'

const FILE: PreviewApp = { kind: 'file', origin: 'rulz-preview://app', startUrl: 'rulz-preview://app/index.html' }
const SERVER = serverApp('http://localhost:5173/')

describe('the app and its addresses', () => {
  it('a server must be on this computer', () => {
    expect(serverApp(' http://0.0.0.0:3000/x?y#z ')).toEqual({ kind: 'server', origin: 'http://localhost:3000', startUrl: 'http://localhost:3000/x?y#z' })
    expect(serverApp('https://127.0.0.1:8443').origin).toBe('https://127.0.0.1:8443')
    expect(serverApp('http://[::1]:80/').origin).toBe('http://[::1]')
    for (const bad of ['http://example.com', 'http://localhost.example.com', 'http://192.168.1.5:3000', 'http://127.0.0.1@example.com', 'http://user:pw@localhost', 'file:///C:/x', 'localhost:3000', 'javascript:1', 'rulz-preview://app/', 'x', '']) expect(() => serverApp(bad), bad).toThrow(/preview only shows/)
  })

  it('only its own scheme, host and port are the app', () => {
    for (const u of ['http://localhost:5173/', 'http://LOCALHOST:5173/a?b']) expect(isAppUrl(u, SERVER), u).toBe(true)
    for (const u of ['http://localhost:5174/', 'https://localhost:5173/', 'http://127.0.0.1:5173/', 'http://localhost/', 'http://localhost:5173.example.com/', 'http://localhost:5173@example.com/', 'blob:http://localhost:5173/x', 'rulz-preview://app/', 'nonsense']) expect(isAppUrl(u, SERVER), u).toBe(false)
    expect(isAppUrl('rulz-preview://app/a/b.html?x#y', FILE)).toBe(true)
    for (const u of ['rulz-preview://other/', 'rulz-preview://app:1/', 'rulz-preview://x@app/', 'file:///x', 'http://app/', 'data:text/html,x', 'about:blank']) expect(isAppUrl(u, FILE), u).toBe(false)
  })

  it('frames show web pages and what the page made itself, nothing else', () => {
    for (const u of ['https://example.com/', 'http://example.com', 'data:text/html,x', 'blob:null/x', 'about:blank', 'about:srcdoc', 'rulz-preview://app/x.html']) expect(isFrameUrl(u, FILE), u).toBe(true)
    for (const u of ['file:///x', 'chrome://version', 'chrome-extension://abc/x', 'about:config', 'ms-settings:', 'view-source:https://example.com', 'devtools://x', 'mailto:x', 'ftp://x/']) expect(isFrameUrl(u, FILE), u).toBe(false)
  })
})

describe('externalUrl', () => {
  it('lets plain web and mail addresses through', () => {
    expect(externalUrl('https://example.com/a?b=c#d')).toBe('https://example.com/a?b=c#d')
    expect(externalUrl('mailto:me@example.com?subject=Hi%20there&body=a%26b')).toBe('mailto:me@example.com?subject=Hi%20there&body=a%26b')
    expect(externalUrl('mailto:a@x.org,b@x.org')).toBe('mailto:a@x.org,b@x.org')
  })

  it('takes out what could fool the owner or another program', () => {
    expect(externalUrl('https://bank.com@evil.example/')).toBe('https://evil.example/')
    expect(externalUrl('mailto:x@y.z?attach=C:/secret.txt&Subject=1&attachment=2')).toBe('mailto:x@y.z?subject=1')
    const hostile = externalUrl('mailto:x"%20/select%20C:\\&calc@y.z?body="%22 --flag \'`$(x)')
    expect(hostile).not.toMatch(/["'\s\\`$()]/)
  })

  it('refuses every other kind', () => {
    for (const u of ['file:///C:/x', '//server/share', 'javascript:alert(1)', 'ms-settings:', 'search-ms:x', 'vscode://file/x', 'data:text/html,x', 'blob:https://a/b', 'ftp://x', 'tel:1', 'rulz-preview://app/', 'http:', '', `https://example.com/${'x'.repeat(3000)}`, 'mailto:%E0%A4%A']) expect(externalUrl(u), u).toBeNull()
  })
})

describe('clicks', () => {
  it('one click opens one address, soon after it', () => {
    let now = 0
    const gate = new ClickGate(() => now)
    expect(gate.take()).toBe(false)
    gate.saw('click')
    now = 4000
    expect(gate.recent()).toBe(true)
    expect(gate.take()).toBe(true)
    expect(gate.take()).toBe(false)
    gate.saw('click')
    now = 10_000
    expect(gate.take()).toBe(false)
    // A file may take longer to make.
    expect(gate.takeForFile()).toBe(true)
    expect(gate.takeForFile()).toBe(false)
    gate.saw('click')
    gate.forget()
    expect([gate.take(), gate.takeForFile(), gate.recent()]).toEqual([false, false, false])
  })

  it('another key allows copying and saving, but does not lead out, nor make an old click new', () => {
    let now = 0
    const gate = new ClickGate(() => now)
    gate.saw('key')
    expect([gate.recent(), gate.take(), gate.takeForFile()]).toEqual([true, false, true])
    gate.saw('click')
    now = 6000
    gate.saw('key')
    expect(gate.take()).toBe(false)
  })

  it('moving the mouse, scrolling or holding a key is not a click', () => {
    for (const type of ['mouseMove', 'mouseEnter', 'mouseWheel', 'keyUp', 'char', 'mouseDown']) expect(ownerInput({ type, key: 'a' }), type).toBeNull()
    expect(ownerInput({ type: 'rawKeyDown', key: 'Enter', modifiers: ['isAutoRepeat'] })).toBeNull()
    for (const type of ['mouseUp', 'gestureTap', 'touchEnd']) expect(ownerInput({ type }), type).toBe('click')
  })

  it('Enter and Space are a click, characters a key, and keys with another use nothing', () => {
    const key = (key: string, ...modifiers: string[]): unknown => ownerInput({ type: 'rawKeyDown', key, modifiers })
    for (const k of ['Enter', ' ']) expect(key(k), k).toBe('click')
    expect(key('Enter', 'shift')).toBe('click')
    for (const k of ['a', 'É', '漢', '😀', '0']) expect(key(k), k).toBe('key')
    expect([key('s', 'control'), key('Enter', 'control'), key('c', 'meta')]).toEqual(['key', 'key', 'key'])
    for (const k of ['Shift', 'Control', 'Alt', 'AltGraph', 'Meta', 'Escape', 'Tab', 'CapsLock', 'ArrowDown', 'PageDown', 'F5', 'F11', 'PrintScreen', 'Dead', 'Unidentified', '']) expect(key(k), k).toBeNull()
    // Zoom and reload are the window's own.
    for (const k of ['+', '-', '=', '0', 'r', 'R']) expect(key(k, 'control'), k).toBeNull()
    expect(ownerInput({ type: 'rawKeyDown' })).toBeNull()
  })
})

describe('mayRequest', () => {
  const may = (url: string, resourceType = 'image', extra: object = {}, app = FILE): boolean => mayRequest({ url, resourceType, ...extra }, app)

  it('file: addresses and unknown kinds never, for any app and any kind of request', () => {
    for (const app of [FILE, SERVER])
      for (const type of ['mainFrame', 'subFrame', 'stylesheet', 'script', 'image', 'font', 'object', 'xhr', 'ping', 'media', 'other'])
        for (const u of ['file:///C:/x', 'file://server/share/x', 'FILE:/x', 'ftp://x/', 'chrome://version', 'chrome-extension://x/', 'devtools://x', 'filesystem:http://x/', 'view-source:http://x', 'x', '']) expect(may(u, type, {}, app), `${type} ${u}`).toBe(false)
  })

  it('project files only for the app\'s own pages, and scripts only to run', () => {
    expect(may('rulz-preview://app/a.png', 'image', { initiatorOrigin: 'rulz-preview://app', frames: ['rulz-preview://app/index.html'] })).toBe(true)
    expect(may('rulz-preview://app/a.png', 'image', {}, SERVER)).toBe(false)
    expect(may('rulz-preview://app/a.js', 'script', { initiatorOrigin: 'https://example.com' })).toBe(false)
    expect(may('rulz-preview://app/a.js', 'script', { initiatorOrigin: 'null', frames: ['data:text/html,x', 'https://example.com/', 'rulz-preview://app/'] })).toBe(false)
    expect(may('rulz-preview://app/a.js', 'script', { initiatorOrigin: 'null', frames: ['about:srcdoc', 'rulz-preview://app/'] })).toBe(true)
    expect(may('rulz-preview://app/a.js', 'subFrame')).toBe(false)
    expect(may('rulz-preview://app/a.MJS?x', 'object')).toBe(false)
    expect(may('rulz-preview://app/a.html', 'subFrame')).toBe(true)
  })

  it('no project files for a page without an origin once a frame from the internet was there', () => {
    const own = { initiatorOrigin: 'null', frames: ['data:text/html,x', 'rulz-preview://app/'] }
    expect(may('rulz-preview://app/a.js', 'script', own)).toBe(true)
    expect(may('rulz-preview://app/a.js', 'script', { ...own, strangers: true })).toBe(false)
    expect(may('rulz-preview://app/a.js', 'script', { initiatorOrigin: 'rulz-preview://app', frames: ['rulz-preview://app/'], strangers: true })).toBe(true)
    // A worker has no frames, only the origin of its page; without either nothing says who asks.
    expect(may('rulz-preview://app/a.js', 'script', { initiatorOrigin: 'rulz-preview://app', frames: [], strangers: true })).toBe(true)
    expect(may('rulz-preview://app/a.js', 'script', { frames: [], strangers: true })).toBe(false)
    for (const u of ['https://example.com/', 'HTTP://localhost:9/']) expect(isStranger(u, FILE), u).toBe(true)
    for (const u of ['rulz-preview://app/x', 'data:text/html,x', 'about:srcdoc']) expect(isStranger(u, FILE), u).toBe(false)
    expect([isStranger('http://localhost:5173/x', SERVER), isStranger('http://localhost:5174/', SERVER)]).toEqual([false, true])
  })

  it('the internet for the page\'s parts, but never as the page itself', () => {
    for (const type of ['subFrame', 'script', 'xhr', 'image', 'ping']) expect(may('https://cdn.example.com/x.js', type), type).toBe(true)
    expect(may('wss://example.com/', 'webSocket')).toBe(true)
    for (const u of ['https://example.com/', 'http://localhost:9999/', 'data:text/html,x', 'blob:rulz-preview://app/x']) expect(may(u, 'mainFrame'), u).toBe(false)
    expect(may('http://localhost:5174/', 'mainFrame', {}, SERVER)).toBe(false)
    expect(may('http://localhost:5173/x', 'mainFrame', {}, SERVER)).toBe(true)
  })
})

describe('project files', () => {
  const base = mkdtempSync(join(tmpdir(), 'rulz-preview-policy-'))
  const root = join(base, 'My #1 app')
  const alias = join(base, 'alias')
  const put = (rel: string): void => {
    mkdirSync(join(root, rel, '..'), { recursive: true })
    writeFileSync(join(root, rel), rel)
  }
  const find = async (path: string, scheme = 'rulz-preview://app/'): Promise<string> => (await findProjectFile(root, scheme + path)).kind
  let links = true

  beforeAll(() => {
    for (const f of ['index.html', 'a b/c#d.js', 'password.js', 'node_modules/lib/index.js', 'node_modules/lib/.env', '.env', '.git/config', 'certs/server.key', 'secrets.json', 'notes.txt', '../outside/x.js', '../x.js', '.github/workflows/a.yml', 'app.asar/x.js']) put(f)
    try {
      // Junctions on Windows, which need no special rights there.
      symlinkSync(join(base, 'outside'), join(root, 'out'), 'junction')
      symlinkSync(join(root, 'a b'), join(root, 'in'), 'junction')
      symlinkSync(join(root, '.git'), join(root, 'pics'), 'junction')
      symlinkSync(join(root, 'out'), join(root, 'twice'), 'junction')
      symlinkSync(join(root, 'loop'), join(root, 'loop'), 'junction')
      // The project opened by another name, and links that use that name.
      symlinkSync(root, alias, 'junction')
      symlinkSync(join(alias, 'a b'), join(root, 'named'), 'junction')
      symlinkSync(join(realpathSync.native(root), 'a b'), join(root, 'real'), 'junction')
      symlinkSync(join(alias, '.git'), join(root, 'named-git'), 'junction')
      symlinkSync(join(alias, 'out'), join(root, 'named-out'), 'junction')
    } catch {
      links = false
    }
  })
  afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 }))

  it('finds the files of the project', async () => {
    for (const p of ['index.html', 'a%20b/c%23d.js', 'password.js', 'node_modules/lib/index.js', 'index.html?x=../../y#z', './a%20b/../index.html']) expect(await find(p), p).toBe('file')
    for (const p of ['nothing.png', 'no/such/thing', '', 'a%20b/', 'a%20b', 'index.html/x']) expect(await find(p), p).toBe('missing')
  })

  it('never outside the project, however it is written', async () => {
    for (const p of ['..%2fx.js', '..%5cx.js', '%2e%2e%2fx.js', 'a%20b/..%2f..%2fx.js', 'a%00b', '%E0%A4%A', 'index.html%3A%3A$DATA', 'C%3A/x', '%5C%5Cserver%5Cshare%5Cx', '%5C%5C%3F%5CC%3A%5Cx', '/server/share', '//x', 'con', 'NUL.txt', 'com1', 'aux.html', 'lpt%C2%B9.js', 'index.html.', 'index.html%20', 'app.asar/x.js']) expect(await find(p), p).toBe('refused')
    // The address itself drops "..": what is left is a path inside the project.
    for (const p of ['../x.js', '%2e%2e/x.js', '../../../x.js']) expect(await find(p), p).toBe('missing')
    for (const s of ['file:///', 'rulz-preview://other/', 'rulz-preview://app:80/', 'http://app/', '']) expect(await find('index.html', s), s).toBe('refused')
  })

  it('never what may hold keys or passwords', async () => {
    for (const p of ['.env', '.ENV', '.git/config', '.GIT/config', 'certs/server.key', 'secrets.json', 'node_modules/lib/.env', '.github/workflows/a.yml', '.env.missing', 'x/id_rsa']) expect(await find(p), p).toBe('refused')
  })

  it('a short name of Windows (8.3) does not hide them', async () => {
    for (const p of ['SECRET~1.JSO', 'GIT~1/config', 'ENV~1', 'certs/SERVER~1.KEY']) expect(await find(p), p).not.toBe('file')
  })

  it('knows private names from names that only sound like them', () => {
    for (const p of ['password-generator/index.html', 'forgot-password.html', 'tokens.css', 'js/token.js', 'id_card.png', 'node_modules/x/dist/x.js', 'src/environment.js', 'secret-santa/index.html', 'js/secret-santa.js', 'top-secret.html', 'img/secret.png', 'tokens/colors.js', 'js/tokens.js', 'secret-keyboard.js']) expect(isPrivatePath(p), p).toBe(false)
    for (const p of ['passwords.txt', 'token.json', 'my-token', 'secret.js', 'my-secrets.mjs', 'secrets/config.js', 'credentials.js', 'secret_key.js', 'js/secretKey.js', 'apiSecret.js', 'apiToken.js', 'api-tokens.mjs', 'secret-config.js', 'client_secret.json', '.npmrc', 'data.sqlite', 'node_modules/.env', 'a/.ssh/config', 'id_rsa.js', 'key.PEM', '.env.local', '.env ']) expect(isPrivatePath(p), p).toBe(true)
  })

  it('follows links inside the project only (skipped when this system does not let a test make one)', async ({ skip }) => {
    if (!links) skip('this system does not let a test make a link')
    for (const p of ['in/c%23d.js', 'real/c%23d.js']) expect(await find(p), p).toBe('file')
    for (const p of ['out/x.js', 'twice/x.js', 'out/nothing', 'pics/config', 'loop', 'loop/x']) expect(await find(p), p).toBe('refused')
    const byAlias = async (p: string): Promise<string> => (await findProjectFile(alias, 'rulz-preview://app/' + p)).kind
    for (const p of ['real/c%23d.js', 'named/c%23d.js']) expect(await byAlias(p), p).toBe('file')
    for (const p of ['out/x.js', 'named-out/x.js', 'named-git/config', 'loop/x']) expect(await byAlias(p), p).toBe('refused')
    // Opened by its own name, the other name is a place outside the project like any other.
    expect(await find('named/c%23d.js')).toBe('refused')
  })

  it('opens web pages of the project only', async () => {
    expect(await fileApp(root, 'index.html')).toEqual({ ...FILE, startUrl: 'rulz-preview://app/index.html' })
    put('sub/#% page.html')
    expect((await fileApp(root, 'sub\\#% page.html')).startUrl).toBe('rulz-preview://app/sub/%23%25%20page.html')
    await expect(fileApp(root, 'nothing.html')).rejects.toThrow('There is no page "nothing.html" in your project.')
    for (const bad of ['../x.html', join(base, 'x.html'), '.env', 'a/../../x']) await expect(fileApp(root, bad), bad).rejects.toThrow(/outside your project folder, or its name/)
    await expect(fileApp(root, 'notes.txt')).rejects.toThrow(/not a web page/)
  })

  it('serves them so that a page can not read text and data it only shows', () => {
    expect(FILE_PAGE_POLICY).not.toContain('rulz-preview')
    expect(FILE_PAGE_POLICY).not.toContain('*')
    for (const f of ['a.html', 'a.js']) expect(fileHeaders(f)['Content-Security-Policy']).toBe(FILE_PAGE_POLICY)
    for (const f of ['a.json', 'a.txt', 'README', 'a.php', 'a.xml', 'a.css']) expect(fileHeaders(f)['Content-Security-Policy']).toBe(`${FILE_PAGE_POLICY}; sandbox`)
    expect(fileHeaders('A.HTML')).toMatchObject({ 'Content-Type': 'text/html', 'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'no-store' })
    expect(fileHeaders('x.exe')['Content-Type']).toBe('application/octet-stream')
  })

  it('serves parts of a file', () => {
    expect(rangeOf(null, 10)).toBeNull()
    expect(rangeOf('bytes=0-', 10)).toEqual({ start: 0, end: 9 })
    expect(rangeOf('bytes=2-5', 10)).toEqual({ start: 2, end: 5 })
    expect(rangeOf('bytes=2-500', 10)).toEqual({ start: 2, end: 9 })
    expect(rangeOf('bytes=-3', 10)).toEqual({ start: 7, end: 9 })
    for (const bad of ['bytes=10-', 'bytes=5-2', 'bytes=0-']) expect(rangeOf(bad, bad === 'bytes=0-' ? 0 : 10), bad).toBe('bad')
    for (const odd of ['bytes=-', 'bytes=1-2,4-5', 'lines=1-2']) expect(rangeOf(odd, 10), odd).toBeNull()
  })
})

describe('text', () => {
  it('the saved session is named by a hash of the key alone', () => {
    const p = previewPartition('C:\\Users\\Ann\\..\\persist:check-page')
    expect(p).toMatch(/^persist:preview-[0-9a-f]{40}$/)
    expect(previewPartition('a')).not.toBe(previewPartition('b'))
    expect(previewPartition('a')).toBe(previewPartition('a'))
  })

  it('loses control and hidden characters, and is cut', () => {
    expect(plainLine('a\u0000b\u001b[31m\r\nc\u202ed\u200be\ufeff', 100)).toBe('a b [31m c d e')
    expect(plainLine('x'.repeat(5000), 10)).toBe('xxxxxxxxx…')
    // encodeURIComponent throws for half an emoji.
    expect(() => encodeURIComponent(plainLine('😀'.repeat(50), 10))).not.toThrow()
    expect(plainLine(undefined, 10)).toBe('')
    expect(plainText('one\r\n\ttwo\u202e\u0007', 100)).toBe('one\n    two ')
    expect(previewTitle('My\u202e app\n')).toBe('Preview: My app')
    expect(previewTitle('')).toBe('Preview: your app')
  })
})

describe('errors', () => {
  const line = (message: string, more: object = {}, app = FILE): string | undefined => scriptProblem({ level: 'error', message, ...more }, app)?.message

  it('keeps the page\'s own script errors, with where they are', () => {
    expect(scriptProblem({ level: 'error', message: 'Uncaught TypeError: x', sourceId: 'rulz-preview://app/js/my%20app.js?v=1', lineNumber: 7, frameUrl: 'rulz-preview://app/' }, FILE)).toEqual({ kind: 'script', message: 'Uncaught TypeError: x', source: 'js/my app.js', line: 7 })
    expect(line('Uncaught x', { level: 'warning' })).toBeUndefined()
    expect(line("Failed to find a valid digest in the 'integrity' attribute for resource 'https://cdn.example.com/x.js'")).toBeDefined()
  })

  it('leaves out the internet\'s failures and frames', () => {
    expect(line('ad broke', { frameUrl: 'https://ads.example.com/' })).toBeUndefined()
    expect(line('Failed to load resource: net::ERR_FAILED')).toBeUndefined()
    expect(line("Access to fetch at 'https://api.example.com/x' from origin 'http://localhost:5173' has been blocked by CORS policy", {}, SERVER)).toBeUndefined()
    expect(line("WebSocket connection to 'wss://example.com/' failed", {}, SERVER)).toBeUndefined()
    expect(line("WebSocket connection to 'ws://localhost:5173/x' failed", {}, SERVER)).toBeDefined()
  })

  it('says our own rules as what they mean', () => {
    expect(line(`Connecting to 'rulz-preview://app/data/list.json' violates the following Content Security Policy directive: "${FILE_PAGE_POLICY}". The action has been blocked.`)).toMatch(/^The page tried to read another file of the project \(data\/list\.json\) with fetch.*local server\.$/)
    expect(line("Fetch API cannot load rulz-preview://app/data.json. Refused to connect because it violates the document's Content Security Policy.")).toBeUndefined()
    // The page's own policy is the page's own business.
    expect(line(`Connecting to 'https://x.example/' violates the following Content Security Policy directive: "connect-src 'self'".`)).toMatch(/^Connecting to/)
  })

  it('counts the app\'s own missing and failing files only', () => {
    expect(requestProblem({ url: 'http://localhost:5173/a%20b.png', status: 404 }, SERVER)).toEqual({ kind: 'missing', message: '/a b.png was not found', source: '/a b.png' })
    expect(requestProblem({ url: 'http://localhost:5173/api', status: 500 }, SERVER)?.message).toBe('/api failed with status 500')
    expect(requestProblem({ url: 'http://localhost:5173/api', error: 'net::ERR_CONNECTION_REFUSED' }, SERVER)?.message).toMatch(/server did not answer/)
    for (const r of [{ url: 'http://localhost:5173/', status: 200 }, { url: 'http://localhost:5173/favicon.ico', status: 404 }, { url: 'http://localhost:5174/x', status: 500 }, { url: 'https://fonts.example.com/x', status: 404 }, { url: 'https://fonts.example.com/x', error: 'net::ERR_NAME_NOT_RESOLVED' }, { url: 'http://localhost:5173/x', error: 'net::ERR_ABORTED' }, { url: 'http://localhost:5173/x', error: 'net::ERR_BLOCKED_BY_CLIENT' }]) expect(requestProblem(r, SERVER), JSON.stringify(r)).toBeNull()
  })

  it('says why a file is refused', () => {
    expect(refusedProblem('rulz-preview://app/js/secrets.js?v=1', FILE)).toEqual({ kind: 'missing', message: expect.stringMatching(/ the file js\/secrets\.js: its name says that it may hold keys or passwords\. .* another name\.$/), source: 'js/secrets.js' })
    expect(refusedProblem('rulz-preview://app/linked/x.js', FILE).message).toMatch(/linked\/x\.js: it is outside the project folder/)
  })

  it('starts again only when the next page arrives, with what is missing for that one', () => {
    const list = new ProblemList()
    const messages = (): string[] => list.list().map((p) => p.message)
    list.add({ kind: 'script', message: 'old' })
    list.add({ kind: 'missing', message: 'gone.png' })
    list.begin()
    expect(messages()).toEqual(['old', 'gone.png'])
    // That one never came; another one does.
    list.add({ kind: 'missing', message: 'the download' })
    list.begin()
    list.add({ kind: 'script', message: 'still old' })
    list.add({ kind: 'missing', message: 'next.html' })
    expect(messages()).toEqual(['old', 'gone.png', 'the download', 'still old', 'next.html'])
    list.arrive()
    expect(messages()).toEqual(['next.html'])
    list.add({ kind: 'script', message: 'new' })
    expect(messages()).toEqual(['next.html', 'new'])
  })

  it('counts the same one, and stops at a limit', () => {
    const list = new ProblemList()
    for (let i = 0; i < 3; i++) list.add({ kind: 'script', message: 'a\u0007b', source: 'x.js', line: 2 })
    list.add({ kind: 'missing', message: 'x'.repeat(9999) })
    expect(list.list()[0]).toEqual({ kind: 'script', message: 'a b', source: 'x.js', line: 2, count: 3 })
    expect(list.list()[1].message).toHaveLength(500)
    list.clear()
    expect(list.list()).toEqual([])
    for (let i = 0; i < 500; i++) list.add({ kind: 'script', message: `e${i}` })
    expect(list.list()).toHaveLength(50)
    expect(list.add({ kind: 'script', message: 'one more' })).toBe(false)
    expect(list.add({ kind: 'script', message: 'e1' })).toBe(true)
  })
})

describe('memory that fills up', () => {
  /** Beats four times a second: growth in MB, and the share of a processor the page uses. Gives the second it was ended in. */
  const run = (grow: (second: number) => number, busy = 1, seconds = 60): number | null => {
    const w = new PileWatch()
    let memory = 200e6
    for (let i = 0; i < seconds * 4; i++) {
      memory += (grow(i / 4) * 1e6) / 4
      if (w.endless(i * 250, memory, () => (i / 4) * busy)) return i / 4
    }
    return null
  }
  it('ends a page only when it goes on and on while the page is busy', () => {
    expect(run(() => 50)).toBeGreaterThan(15)
    expect(run(() => 50)).toBeLessThan(30)
    expect(run(() => 400)).toBeLessThan(5)
    // Not busy, a big file made once, the same again and again with the memory given back, and slow growth.
    expect(run(() => 50, 0.1)).toBeNull()
    expect(run((s) => (s < 3 ? 300 : 0))).toBeNull()
    expect(run((s) => (s % 6 < 3 ? 300 : -300))).toBeNull()
    expect(run(() => 5)).toBeNull()
  })
})
