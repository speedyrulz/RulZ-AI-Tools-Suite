// The app's bridge to the dashboard (mqo/app/static/tools-bridge.js): what it sets before the dashboard starts,
// and how it finds a verify.json's images. node --test tests/tools_bridge.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'mqo/app/static/tools-bridge.js'), 'utf8');
const app = fs.readFileSync(path.join(root, 'mqo/app/static/app.js'), 'utf8');

function load(search) {
  const attrs = {};
  const replaced = [];
  const window = {};
  const context = {
    window,
    location: { search, pathname: '/tools', hash: '' },
    history: { replaceState: (s, t, url) => replaced.push(url) },
    document: {
      documentElement: { setAttribute: (k, v) => { attrs[k] = v; } },
      addEventListener() {},
    },
    URLSearchParams,
    sessionStorage: { getItem: () => null },
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  return { attrs, replaced, tools: window.mqoTools };
}

test('opens on the page and theme the app asks for, dark by default', () => {
  let r = load('?page=verify&theme=light');
  assert.equal(r.attrs['data-mqo-page'], 'verify');
  assert.equal(r.attrs['data-theme'], 'light');
  assert.equal(r.attrs['data-mqo'], '');
  assert.deepEqual(r.replaced, ['/tools?page=verify&theme=light#verify']);
  r = load('?page=job');  // the Job builder is gone from the app
  assert.equal(r.attrs['data-theme'], 'dark');
  assert.equal(r.attrs['data-mqo-page'], 'mix');
  assert.equal(r.replaced[0].endsWith('#optimize'), true);
  r = load('?page=nonsense&theme=x');
  assert.equal(r.attrs['data-mqo-page'], 'mix');
  assert.equal(r.attrs['data-theme'], 'dark');
  assert.equal(r.replaced[0].endsWith('#optimize'), true);
});

test('finds every image a verify.json names, once each', () => {
  const { pngPaths } = load('').tools._internal;
  const verify = {
    samples: [{ baseline: 'verify/11_bf16.png', mixed: 'verify/11_mix.png', refs: [{ image: 'verify/11_int8.png' }] },
      { baseline: 'verify/11_bf16.png', note: 'not an image', mixed: 'VERIFY/12_MIX.PNG' }],
    count: 3,
  };
  assert.deepEqual(Array.from(pngPaths(verify)), ['verify/11_bf16.png', 'verify/11_mix.png', 'verify/11_int8.png', 'VERIFY/12_MIX.PNG']);
});

test('reads a verify.json\'s images from its folder, Windows or POSIX, and nothing outside it', () => {
  const { join, dirOf, baseOf } = load('').tools._internal;
  assert.equal(dirOf('C:\\runs\\a\\verify.json'), 'C:\\runs\\a');
  assert.equal(join('C:\\runs\\a', 'verify/11_mix.png'), 'C:\\runs\\a\\verify\\11_mix.png');
  assert.equal(join('/home/me/runs/a', 'verify\\11_mix.png'), '/home/me/runs/a/verify/11_mix.png');
  for (const bad of ['D:/elsewhere/x.png', 'C:x.png', '/tmp/x.png', '\\\\server\\share\\x.png', '//server/share/x.png',
    '../x.png', 'verify/../../x.png', 'verify\\..\\x.png']) {
    assert.equal(join('C:\\runs\\a', bad), null, bad);
  }
  assert.equal(baseOf('C:/runs/a/verify\\11_mix.png'), '11_mix.png');
});

test('the app page asks for the state again only when the last answer is in', async () => {
  const waiting = [];
  let tick = null;
  const context = { S: { page: 'none' }, railCard() {}, Date, document: { hidden: false, addEventListener() {} }, api: () => new Promise((resolve) => waiting.push(resolve)),
    setInterval: (f) => { tick = f; } };
  vm.createContext(context);
  vm.runInContext(app.slice(app.indexOf('// ---- polling ----')), context);
  assert.equal(waiting.length, 1);  // the first question, when the page opens
  tick(); tick();
  assert.equal(waiting.length, 1);  // a slow answer is waited for
  vm.runInContext('refresh()', context);
  assert.equal(waiting.length, 2);  // a button asks at once
  waiting.forEach((resolve) => resolve({ jobs: [] }));
  await new Promise((resolve) => setImmediate(resolve));
  tick();
  assert.equal(waiting.length, 3);
});
