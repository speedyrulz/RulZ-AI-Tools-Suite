// Web page text: a page full of openings without a close must not hold up the app, and normal pages read as before.
import { describe, expect, it } from 'vitest'
import { htmlTitle, htmlToText } from '../src/main/web/html'

describe('a malformed page', () => {
  // The old expressions took minutes to hours on these: they looked to the end of the page again at each opening.
  it.each(['<!--', '<', '<p ', '<script ', '<nav>', '<head><nav>', '<h1 ', '<li ', '<title>', '<title', '</p ', '&', '<script></nav>', '<nav-x>', '</nav-', '<nav-'])('with many "%s" is read in a moment', (piece) => {
    const html = piece.repeat(Math.floor((1024 * 1024) / piece.length))
    const t = performance.now()
    htmlToText(html)
    htmlTitle(html)
    expect(performance.now() - t).toBeLessThan(3_000)
  }, 30_000)
})

describe('page text', () => {
  it.each([
    ['comments and elements', 'a<!-- x <p>y</p> --><SCRIPT type="a>b">if (a < b) {}</Script >b<nav class=x><nav>in</nav>after</nav>c', 'a b afterc'],
    ['an element or comment that never ends', '<p>one</p><script>two<p>three</p><!-- four', 'one\ntwo\nthree\n<!-- four'],
    ['a closing tag of another kind', '<header>H</header><head-x>1</head><p>2</p>', 'H\n\n2'],
    ['a > inside an attribute', '<p title="a > b">text</p>', 'b">text'],
    ['headings, lists and breaks', '<H2 id=a>Two</H2><ul><li>x<li>y</ul>a<br/>b<hr>c', '## Two\n\n- x\n- y\na\nb\nc'],
    ['CDATA and a < in text', '<p>1 < 2</p><![CDATA[x > y]]><p>z', '1 y]]>\nz'],
    ['text after the last tag', '<b>x</b> tail < end', 'x tail < end']
  ])('keeps its form: %s', (_what, html, text) => {
    expect(htmlToText(html)).toBe(text)
  })

  it.each([
    ['nav-bar', '<nav-bar><a>Home</a></nav-bar><main><h1>Title</h1><p>The whole article.</p></main><nav>links</nav><p>end</p>', 'Home\n\n# Title\n\nThe whole article.\n\nend'],
    ['svg-icon', '<Svg-Icon name="x"></svg-icon><h1>Title</h1><p>Intro.</p><p><button><svg><path/></svg></button> tail</p>', '# Title\n\nIntro.\n\ntail'],
    ['button-group', '<button-group>a</button-group><p>One.</p><button>Go</button><p>two</p>', 'a\nOne.\n\ntwo']
  ])("keeps the article after a page's own element <%s>", (_name, html, text) => {
    expect(htmlToText(html)).toBe(text)
  })

  it('finds the title as before', () => {
    expect(htmlTitle('<svg><TITLE lang="en">A\n &amp; B</Title></svg><title>no</title>')).toBe('A & B')
    expect(htmlTitle('<title>open')).toBe('')
    expect(htmlTitle('<title')).toBe('')
    expect(htmlTitle('no title')).toBe('')
  })
})
