// The look points of 30 December 2026: the dashboard's small labels are in sentence case, in the style and in the text.
// node --test tests/look_points_2026_12_30.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const html = fs.readFileSync(path.resolve(__dirname, '..', 'dashboard/index.html'), 'utf8');

test('the report and summary labels are not drawn in capitals', () => {
  for (const name of ['meta-label', 'sum-label']) {
    const rule = html.match(new RegExp(`^\\.${name} \\{([^}]*)\\}`, 'm'))[1];
    assert.doesNotMatch(rule, /uppercase|letter-spacing/, name);
  }
});

test('their words read in sentence case', () => {
  const labels = [...html.matchAll(/class="(?:meta|sum)-label">([^<]*)</g)].map((m) => m[1]);
  assert.ok(labels.length >= 17);
  // after the first word only names and abbreviations keep a capital
  const names = new Set(['GPU', 'SSIM', 'LPIPS', 'VRAM', 'BF16', 'Σ']);
  for (const label of labels) {
    const later = label.replace(/[(),]/g, ' ').split(/\s+/).filter(Boolean).slice(1);
    assert.deepEqual(later.filter((w) => /^\p{Lu}/u.test(w) && !names.has(w)), [], label);
  }
});
