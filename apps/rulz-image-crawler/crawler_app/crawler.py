"""Page loading with Playwright: render, scroll for lazy images, then collect image candidates and links."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from playwright.async_api import BrowserContext
from playwright.async_api import Error as PlaywrightError

from .urls import (
    best_from_srcsets,
    browser_url,
    css_urls,
    is_svg_url,
    looks_like_image_file,
    looks_like_page,
    normalize_image_url,
    normalize_page_url,
    original_candidates,
    page_key,
    parse_srcset,
    remove_dot_segments,
    resolve_url,
    url_origin,
    whatwg_clean,
)

log = logging.getLogger("crawler_app.crawler")

# Scrolls one viewport at a time so lazy loaders fire. At the bottom it gives infinite-scroll pages
# up to 600 ms to append more; when the page stops growing it stops, then returns to the top. 'instant':
# with the page's own scroll-behavior: smooth each step would be cut short by the next.
SCROLL_JS = """async (maxSteps) => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const height = () => document.documentElement.scrollHeight;
  for (let i = 0; i < maxSteps; i++) {
    window.scrollBy({top: window.innerHeight, behavior: 'instant'});
    await sleep(150);
    if (window.scrollY + window.innerHeight < height() - 2) continue;
    const before = height();
    let grew = false;
    for (let t = 0; t < 6 && !grew; t++) {
      await sleep(100);
      grew = height() > before;
    }
    if (!grew) break;
  }
  window.scrollTo({top: 0, behavior: 'instant'});
}"""

# Waits (up to `ms`) until every <img> has loaded or failed, instead of for network idle, which pages
# with analytics or long polling never reach. (Not document.images: an element named "images" hides it.) A lazy <img>
# in a closed menu or gallery is never loaded, so such a page takes all of `ms`. Leaving early for it was tried: it loses
# pictures that scripts add or a gallery shows in that time, and the copy of one hidden while it was loading.
IMAGES_DONE_JS = """async (ms) => {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if ([...document.querySelectorAll('img')].every(i => i.complete)) return true;
    await new Promise(r => setTimeout(r, 100));
  }
  return false;
}"""
IMAGES_WAIT_MS = 1500
PAGE_CLOSE_TIMEOUT_S = 10.0  # the longest page.close() is waited for
ROBOTS_MAX_BYTES = 500 * 1024  # robots.txt is read up to here
ROBOTS_AT_ONCE = 8  # how many sites are asked for theirs at the same time

EXTRACT_JS = r"""() => {
  // The href of a link inside an <svg> is an object, not a string.
  const href = a => {
    try { return typeof a.href === 'string' ? a.href : new URL(a.getAttribute('href'), document.baseURI).href; }
    catch { return null; }
  };
  // Attributes a gallery keeps the address of the full-size picture in, best first. (Not data-large: often a copy of
  // middle size, smaller than the largest one in srcset.)
  const FULL = ['data-orig-file', 'data-full', 'data-full-src', 'data-hires', 'data-high-res-src', 'data-zoom-image',
    'data-large_image'];
  const full = (...els) => els.filter(Boolean).flatMap(e => FULL.map(n => e.getAttribute(n))).filter(Boolean);
  const imgs = [...document.querySelectorAll('img')].map(i => {
    const sources = i.parentElement && i.parentElement.tagName === 'PICTURE'
      ? [...i.parentElement.querySelectorAll('source')] : [];
    const pic = sources.map(s => s.getAttribute('srcset') || s.getAttribute('data-srcset')).filter(Boolean);
    const wider = sources.filter(s => /^\s*(?:(?:only\s+)?screen\s+and\s+)?\(\s*min-width\s*:[^()]*\)\s*$/i.test(s.media)
      && !matchMedia(s.media).matches).map(s => s.getAttribute('srcset')).filter(Boolean);
    return {
      src: i.getAttribute('src'),
      current: i.currentSrc || null,
      srcset: i.getAttribute('srcset'),
      dsrc: ['data-src', 'data-lazy-src', 'data-original', 'data-lazy'].map(n => i.getAttribute(n)).filter(Boolean),
      dsrcset: i.getAttribute('data-srcset') || i.getAttribute('data-lazy-srcset') || null,
      nw: i.naturalWidth, nh: i.naturalHeight, pic, wider,
      lazypic: sources.some(s => !s.getAttribute('srcset') && s.getAttribute('data-srcset')),
      link: i.closest('a[href]') ? href(i.closest('a[href]')) : null,
      full: full(i, i.closest('a[href]')),
    };
  });
  const bgs = new Set();  // each once: a page's icons can all share one long inline picture
  const tiles = [];  // background pictures that lead somewhere: a link around them, or a full-size attribute
  for (const el of document.querySelectorAll('body *')) {
    const bg = getComputedStyle(el).backgroundImage;
    if (!bg || bg === 'none') continue;
    bgs.add(bg);
    if ((bg.match(/url\(/g) || []).length !== 1) continue;  // several layers: which one would the link be for?
    const a = el.closest('a[href]');
    const more = full(el, a);
    if (a || more.length) tiles.push({bg, link: a ? href(a) : null, full: more});
  }
  const og = [...document.querySelectorAll('meta[property="og:image"], meta[name="og:image"]')]
    .map(m => m.getAttribute('content')).filter(Boolean);
  const links = [...document.querySelectorAll('a[href]')].map(href).filter(Boolean);
  // Links that may lead to the next page of a listing; next_page_link picks one.
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const short = s => clean(s).length <= 40 ? clean(s) : '';
  // Inside a calendar or slideshow. <body> and an element around the whole <main> don't count: their classes describe
  // the page. Nor does a class that only says whether there is one (has-slider, slider-disabled).
  const widgetName = s => clean(s).split(' ').some(c => /calendar|carousel|slider|datepicker/i.test(c)
    && !/^(?:has|no|with|without)[-_]|[-_](?:disabled|enabled|off|on)$/i.test(c));
  const widget = el => {
    for (let e = el; e && e !== document.body && e !== document.documentElement; e = e.parentElement) {
      if (e.querySelector('main, [role="main"]')) return false;
      if (widgetName(e.getAttribute('class')) || widgetName(e.getAttribute('id'))) return true;
    }
    return false;
  };
  const nexts = [];
  for (const el of document.querySelectorAll('a[href], link[rel~="next" i]')) {
    const rel = clean(el.getAttribute('rel')).toLowerCase();
    const text = el.tagName.toLowerCase() === 'a' ? short(el.textContent) : '';
    const label = short(el.getAttribute('aria-label')), title = short(el.getAttribute('title'));
    const up = el.parentElement;
    const cls = clean([el, up === document.body ? null : up].filter(Boolean)
      .map(e => e.getAttribute('class') || '').join(' '));
    const hint = rel.split(' ').includes('next') || /next/i.test(cls)
      || [text, label, title].some(s => /next|older|load more|show more|[\u203a\u00bb\u2192>]/i.test(s));
    if (hint) nexts.push({href: href(el), rel, text, label, title, cls, widget: widget(el)});
  }
  return {base: document.baseURI, imgs, bgs: [...bgs], tiles, og, links: [...new Set(links)], nexts};
}"""


# ---- Press Load more (the option; off, load_page uses none of this) ----------------------------------------------

LOAD_MORE_MAX_CLICKS = 20  # presses per page
LOAD_MORE_MAX_USELESS = 3  # of them, the ones that added no picture
LOAD_MORE_BUDGET_S = 90.0  # what a page may take on top of the usual limit
LOAD_MORE_WAIT_S = 5.0  # how long new pictures are waited for after a press, and a button that is still there
LOAD_MORE_START_S = 0.3  # how long a page has to show its first pictures before it is scrolled
LOAD_MORE_BACK_S = 1.5  # how long a button that worked may stay away once no more comes in
LOAD_MORE_STEP_MS = 500  # how long the pictures in view are waited for at each scroll step
ICON_EDGE = 64  # a picture no bigger than this and without a link (a "loading" wheel) doesn't make a press useful

# One step of SCROLL_JS. True at the bottom of a page that does not grow any more.
STEP_JS = """async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const height = () => document.documentElement.scrollHeight;
  window.scrollBy({top: window.innerHeight, behavior: 'instant'});
  await sleep(150);
  if (window.scrollY + window.innerHeight < height() - 2) return false;
  const before = height();
  for (let t = 0; t < 6; t++) {
    await sleep(100);
    if (height() > before) return false;
  }
  return true;
}"""

# No session of the page sees what a shared worker asks for (PressGuard), and it can run since before the first press. A
# page that finds none goes without, as in the browsers that have none.
NO_SHARED_WORKER_JS = "delete window.SharedWorker;"

# IMAGES_DONE_JS for the pictures in and near the view only: it runs at every step, and a lazy one far down, or in a
# closed menu, would take all of `ms` each time.
NEAR_DONE_JS = """async (ms) => {
  const end = Date.now() + ms;
  const near = i => {
    if (!i.getClientRects().length) return false;
    const r = i.getBoundingClientRect();
    return r.bottom > -window.innerHeight && r.top < 2 * window.innerHeight;
  };
  while (Date.now() < end) {
    if ([...document.querySelectorAll('img')].every(i => i.complete || !near(i))) return true;
    await new Promise(r => setTimeout(r, 100));
  }
  return false;
}"""

TO_THE_TOP_JS = """async () => {
  window.scrollTo({top: 0, behavior: 'instant'});
  await new Promise(r => setTimeout(r, 150));  // as at each step: for lazy loaders
}"""
TO_THE_END_JS = TO_THE_TOP_JS.replace("top: 0", "top: document.documentElement.scrollHeight")

# Which document this is: a page that moves on between two scripts gives no error, only another `born`.
WHERE_JS = "() => ({born: performance.timeOrigin, href: location.href})"
# EXTRACT_JS with every element that has a background or a link, not each address once. `bgs` has what `tiles` says too.
EACH_JS = (
    EXTRACT_JS.replace("bgs.add(bg);", "const it = {at: el, bg}; bgs.add(it);")
    .replace("tiles.push({bg,", "Object.assign(it, {")
    .replace(".map(href).filter(Boolean);", ".map(el => ({at: el, href: href(el)})).filter(l => l.href);")
)
# EACH_JS, and for each picture, background and link its `spot`: which element it is, where on the page it is and
# whether that is in view; the addresses in its data attributes that can be of the picture itself (`says`); and what
# its relative addresses are relative to (`base`): a page that writes /page/2/ into its address while it grows changes
# what they mean, but not for the elements that were there before. So each keeps the base address it was first seen
# with, until it is used for something else; the elements of a page are also looked at right before its address changes.
# Links and "next page" links come out of EACH_JS resolved, so for its run the ones from before say what they said then.
SNAPSHOT_JS = r"""() => {
  // Not el.attributes: in a form that is its field of that name, if it has one.
  const attributesOf = Object.getOwnPropertyDescriptor(Element.prototype, 'attributes').get;
  const notes = window[Symbol.for('rulz-image-crawler')] ||= (() => {
    const known = new WeakMap();
    let n = 0;
    const lazy = ['data-src', 'data-lazy-src', 'data-original', 'data-lazy', 'data-srcset', 'data-lazy-srcset'];
    const says = el => {
      const up = el.parentElement;
      const sources = el.tagName === 'IMG' && up && up.tagName === 'PICTURE' ? up.querySelectorAll('source') : [];
      const all = [el, ...sources].flatMap(e => [...['href', 'src', 'srcset'].map(a => e.getAttribute(a)),
        ...lazy.map(a => e.getAttribute(a)).filter(v => /\W/.test(v || ''))]).filter(Boolean);
      return all.length ? all
        : [...attributesOf.call(el)].filter(a => a.name.startsWith('data-') && /\W/.test(a.value)).map(a => a.value);
    };
    const note = el => {
      const said = says(el);
      let it = known.get(el);
      if (!it) known.set(el, it = {id: ++n, base: document.baseURI});
      else if (!said.every(v => it.said.includes(v))) it.base = document.baseURI;  // not only a lazy loader that ran
      it.said = said;
      return it;
    };
    const noteAll = () => document.querySelectorAll('*').forEach(note);
    window.navigation?.addEventListener?.('navigate', noteAll);
    return {note, noteAll};
  })();
  notes.noteAll();
  const before = [];
  let raw;
  try {
    for (const el of document.querySelectorAll('a[href], link[href]')) {
      const {base} = notes.note(el);
      if (base === document.baseURI) continue;
      try {
        const value = new URL(el.getAttribute('href'), base).href;
        Object.defineProperty(el, 'href', {value, configurable: true});
        before.push(el);
      } catch {}  // an address nobody can read
    }
    raw = (""" + EACH_JS + r""")();
  } finally {
    before.forEach(el => { delete el.href; });
  }
  const own = ({at: el, ...item}) => {
    const {id, base} = notes.note(el), r = el.getBoundingClientRect(), shown = el.getClientRects().length > 0;
    const says = [...attributesOf.call(el)].filter(a => a.name.startsWith('data-') && a.value.length < 2000
        && !/place|low|lq|blur|thumb|tiny|small|pre|next/i.test(a.name))  // not of its placeholder or another picture
      .flatMap(a => a.value.split(/[\s,]+/)).filter(v => /[/.]/.test(v));
    return {...item, base, says, spot: {
      el: id, at: shown ? [r.left + window.scrollX, r.top + window.scrollY, r.width, r.height] : null,
      seen: shown && r.bottom >= 0 && r.top < window.innerHeight && r.right >= 0 && r.left < window.innerWidth,
    }};
  };
  const full = (v, base) => { try { return new URL(v, base).href; } catch { return null; } };
  const imgs = [...document.querySelectorAll('img')].map((el, i) => {
    const it = own({at: el, ...raw.imgs[i]}), {said, base} = notes.note(el);
    if (base === document.baseURI || !it.current) return it;
    // One that was there before but loaded only now (loading=lazy): the browser took the wrong base address too.
    const v = said.flatMap(s => [s, ...s.split(/[\s,]+/)]).find(s => full(s, document.baseURI) === it.current);
    return v ? {...it, current: full(v, base)} : it;
  });
  const inline = new Set();  // a page's icons can all share one long inline picture: once is enough, but for tiles
  const bgs = raw.bgs.filter(({bg, link, full}) => !bg.includes('data:') || link || full
    || !inline.has(bg) && inline.add(bg));
  const all = {...raw, imgs, bgs: bgs.map(own), links: raw.links.map(own)};
  // As one text: anything else Playwright takes apart and puts together again value by value, up to a second of work for
  // a long list. But not where the page has its own idea of JSON (old Prototype.js writes lists wrong).
  let text = null;
  try {
    if (JSON.stringify([{a: [1, 'b']}]) === '[{"a":[1,"b"]}]') text = JSON.stringify(all);
  } catch {}
  return {born: performance.timeOrigin, raw: text ?? all};
}"""

# Finds the button to press and keeps it in `state` (a handle only the crawler holds). "ready", "none", or "wait": the
# one pressed last worked and is away for now. The whole label has to be a known phrase, "Show more comments" is not;
# phrases that speak of loading or of pictures come before a bare "Show more", which often opens a filter list or a
# text, and the lowest on the page comes first. Not pressed: anything in or for a form, and links to an address.
FIND_MORE_JS = r"""({state, wait}) => {
  const things = '(?:images|photos|pictures|pics|results|posts|items)';
  const clear = new RegExp(`^(?:load more(?: ${things})?|(?:show|view|see) more ${things})$`);
  const bare = /^(?:show|view|see) more$/;
  // Around the words only what decorates such a button is taken off: arrows, plus, dots, bars, brackets, icons and one
  // whole number, a count ("(24)", "1,234"). A price stays, and then it is no known phrase: that one sells something.
  const deco = String.raw`(?:[\s+.\-|*()\[\]<>\u00ab\u00bb\u00b7\u02c5\u02c7\u2039\u203a\p{Cf}\p{Co}`
    + String.raw`\u2010-\u2015\u2022-\u2026\u2190-\u23ff\u2500-\u27ff\u2900-\u297f\u2b00-\u2bff\ufe0f]`
    + String.raw`|(?![\u{1f48e}\u{1f4b0}-\u{1f4b9}\u{1fa99}])\p{Extended_Pictographic})*`;  // not gems, money or coins
  const count = String.raw`(?:\d{1,3}(?:[.,]\d{3})+|\d+)?`;
  const around = new RegExp(`^${deco}${count}${deco}|${deco}${count}${deco}$`, 'gu');
  const words = text => {
    const s = (text || '').replace(/\s+/g, ' ').trim().toLowerCase();
    return s.length > 80 ? s : s.replace(around, '');  // no label, and could take the pattern long
  };
  const leads = a => {
    const to = (a.getAttribute('href') || '').trim();
    return to !== '#' && !/^javascript:/i.test(to);
  };
  const rank = el => {
    const said = [words(el.tagName === 'INPUT' ? el.value : el.innerText), words(el.getAttribute('aria-label'))]
      .filter(Boolean);
    if (!said.length || said.some(s => !clear.test(s) && !bare.test(s))) return 0;
    return said.some(s => clear.test(s)) ? 2 : 1;
  };
  // An area cut to nothing: clip-path, or the older clip.
  const cut = (s, r) => {
    const [, shape, args] = /^(\w+)\((.*)\)/.exec(s.clipPath) || [];
    const px = (v, of) => parseFloat(v) * (v.endsWith('%') ? of / 100 : 1);
    if (shape === 'inset') {
      const [top, right = top, bottom = top, left = right] = args.split(' round ')[0].split(' ');
      if (px(top, r.height) + px(bottom, r.height) > r.height - 1) return true;
      if (px(left, r.width) + px(right, r.width) > r.width - 1) return true;
    }
    if (/^(?:circle|ellipse)$/.test(shape) && /^0(?:px|%)?(?: |$)/.test(args)) return true;
    if (shape === 'polygon') {
      const points = args.split(', ').map(p => p.split(' ')).filter(p => p.length === 2);
      if ([0, 1].some(n => new Set(points.map(p => p[n])).size === 1)) return true;
    }
    const [top, right, bottom, left] = (/^rect\((.*)\)/.exec(s.clip) || ['', ''])[1].split(', ').map(parseFloat);
    return /^(?:absolute|fixed)$/.test(s.position) && (right - left <= 1 || bottom - top <= 1);
  };
  // Whether a person can get to see it, scrolling if need be. Something on top of it (a cookie banner) doesn't count.
  const reachable = el => {
    let {left, top, right, bottom} = el.getBoundingClientRect();
    if (right - left <= 1 || bottom - top <= 1) return false;
    let position = 'static';
    // What <body> cuts off is not looked at: a page held still by a banner does that.
    for (let e = el; e && e !== document.body && e !== document.documentElement; e = e.parentElement) {
      const s = getComputedStyle(e), r = e.getBoundingClientRect();
      if (cut(s, r)) return false;
      if (e !== el && s.display !== 'inline' && s.display !== 'contents') {  // (those cut nothing off)
        // One placed out of the flow is cut off only by the box it is placed in.
        const holds = position === 'static' || position === 'relative' || position === 'sticky'
          || [s.transform, s.perspective, s.filter].some(v => v !== 'none')
          || /paint|layout|strict|content/.test(s.contain) || (position === 'absolute' && s.position !== 'static');
        if (!holds) continue;
        const scrolls = v => v === 'auto' || v === 'scroll';
        if (s.overflowY !== 'visible') {
          if (!scrolls(s.overflowY)) [top, bottom] = [Math.max(top, r.top), Math.min(bottom, r.bottom)];
          else if (bottom - r.top + e.scrollTop <= 0 && !/reverse/.test(s.flexDirection)) return false;
          else [top, bottom] = [r.top, r.bottom];
        }
        if (s.overflowX !== 'visible') {
          if (!scrolls(s.overflowX)) [left, right] = [Math.max(left, r.left), Math.min(right, r.right)];
          else if (right - r.left + e.scrollLeft <= 0 && s.direction !== 'rtl') return false;
          else [left, right] = [r.left, r.right];
        }
        if (right - left <= 1 || bottom - top <= 1) return false;
      }
      position = s.position;
    }
    if (right <= 0 || left >= window.innerWidth) return false;
    return position === 'fixed' ? bottom > 0 && top < window.innerHeight
      : bottom + window.scrollY + document.body.scrollTop > 0;
  };
  const usable = el => {
    if (!el.isConnected || el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true') return false;
    if (el.closest('form, [inert]') || el.form) return false;
    if ([el.closest('a[href]'), ...el.querySelectorAll('a[href]')].some(a => a && leads(a))) return false;
    return el.checkVisibility({checkOpacity: true, checkVisibilityCSS: true}) && reachable(el);
  };
  // Its place in the page and its label: a button the page made anew is still the one that was of no use.
  const where = el => {
    const path = [];
    for (let e = el; e && e.parentElement; e = e.parentElement) path.push([...e.parentElement.children].indexOf(e));
    return words(el.innerText) + ' ' + path.join('/');
  };
  if (state.useless) {
    state.dead.add(state.useless);
    state.places.add(state.place);
    state.useless = null;
  }
  let found = [...document.querySelectorAll('button, [role="button" i], input[type="button" i], a')]
    .map((el, at) => ({el, at, rank: rank(el)})).filter(b => b.rank && usable(b.el))
    .filter(b => !state.dead.has(b.el) && !state.places.has(where(b.el)));
  found = found.filter(b => !found.some(o => o !== b && b.el.contains(o.el)));
  found.forEach(b => { b.top = b.el.getBoundingClientRect().top; });
  found.sort((a, b) => b.rank - a.rank || b.top - a.top || b.at - a.at);
  let next = found[0];
  if (wait) {
    next = found.find(b => b.el === state.last) || found.find(b => words(b.el.innerText) === state.label);
    if (!next) return state.last && state.last.isConnected ? 'busy' : 'wait';
  }
  if (!next) return 'none';
  state.last = next.el;
  state.label = words(next.el.innerText);
  state.place = where(next.el);
  return 'ready';
}"""
NEW_STATE_JS = "() => ({dead: new WeakSet(), places: new Set(), last: null, label: '', place: '', useless: null})"
PRESS_JS = """state => {
  if (!state.last.isConnected) return;
  state.last.scrollIntoView({block: 'center', behavior: 'instant'});
  state.last.click();
}"""
USELESS_JS = "state => { state.useless = state.last; }"


@dataclass(frozen=True)
class LoadMore:
    """Given to load_page, it makes it press Load more and collect while scrolling. Never for a search with a saved
    sign-in: a press can do anything the page's own script does."""

    # Whether these pictures are as many as the search still wants from the page.
    enough: Callable[[list[ImageCandidate]], Awaitable[bool]] | None = None
    # Respect robots.txt: asked about the page itself and about what it fetches once a button was pressed (each
    # redirect too); an address it says no to is not asked for and given to `refused`.
    allowed: Callable[[str], Awaitable[bool]] | None = None
    refused: Callable[[str], None] | None = None


class _Addresses:
    """normalize_image_url, normalize_page_url and original_candidates, with their answers kept: for one page, whose
    addresses Collected.read works out again after every press."""

    def __init__(self) -> None:
        self.image = functools.cache(normalize_image_url)
        self.page = functools.cache(normalize_page_url)
        self.originals = functools.cache(original_candidates)


class _Shown:
    """What an element of the page showed at some time: a picture, a background or a link."""

    def __init__(self, item: dict):
        base = item["base"]
        shown = item.get("href") or next(iter(css_urls(item.get("bg") or "")), "")
        if "nw" in item:  # an <img>; the same before and after it has loaded
            shown = _pick_img({**item, "nw": 0, "nh": 0}, base)[0]
        self.address = normalize_image_url(shown or "", base) or ""
        self.says = {normalize_image_url(v, base) for v in item["says"]}  # the addresses in its data attributes
        self.item = item
        self.seen = False  # was in view when the element began to show it
        self.order = self.clicks = 0  # its place among all that came into view (0: it didn't), and the presses so far
        self.then: _Shown | None = None  # what the element showed next, if that can be the same picture


class Collected:
    """What a page showed while it was scrolled and grew, from one SNAPSHOT_JS result after the other. The result begins
    with the baseline, the look a search without Load more takes too, read as it reads it: what such a search finds
    comes first, also under Max images. Then come the pictures that were in view in other looks, in the order they came
    into view, then what else the last look has. Of the ones in between, only what surely was a placeholder is left
    out: one picture too many costs a check, one too few is lost."""

    def __init__(self) -> None:
        self.clicks = self.useful = 0  # presses, and the ones that added pictures
        self.at_first = 0  # pictures before the first press
        self.clear()

    def clear(self) -> None:
        self.baseline: dict | None = None  # the look at the top of the page once it was scrolled through (_collect)
        self.last: dict | None = None
        self.there: set[tuple[str, str]] = set()  # (kind, address) of all in the last look
        self._elements: dict[tuple, dict] = {}  # all each showed, what it shows now and where, if that was in view
        self._shared = {""}  # addresses several elements had at once, and none: can be a placeholder
        self._icons: set[str] = set()
        self._order = 0
        self._addresses = _Addresses()
        self._answer: tuple[tuple, tuple[list[ImageCandidate], list[str]]] | None = None  # the last of `read`

    def add(self, raw: dict) -> bool:
        """False: the page is as it was."""
        if raw == self.last:
            return False
        self.last, self._answer = raw, None
        shown = Counter((k, self._look_at(k, i)) for k in ("imgs", "bgs", "links") for i in raw[k])
        self.there = {*shown}
        self._shared.update(u for (kind, u), n in shown.items() if n > 1 and kind != "links")
        return True

    def _look_at(self, kind: str, item: dict) -> str:
        at, seen = item["spot"]["at"], item["spot"]["seen"]
        el = self._elements.setdefault((kind, item["spot"]["el"]), {"all": {}, "now": None, "at": at, "seen": False})
        stays = bool(at and el["at"]) and all(abs(at[n] - el["at"][n]) < 9 for n in (0, 1))
        key = str([v for k, v in item.items() if k not in ("nw", "nh", "current", "says", "spot")])
        was, now = el["now"], el["all"].get(key)
        if now is None:
            now = el["all"][key] = _Shown(item)
            now.seen = seen
            # Not when `was` is the very picture its data attributes name. A press can have put the next batch in its
            # place. And what was in another element just now has only moved up.
            if was and (now.address in was.says or stays and was.clicks == self.clicks and was.address not in was.says
                        and (now.address == was.address or (kind, now.address) not in self.there)):
                was.then = was.then or now
        el.update(now=now, at=at, seen=seen or stays and el["seen"])
        if el["seen"] and not now.order:  # or its place was in view: a slow loader can show the picture after that
            self._order += 1
            now.order, now.clicks = self._order, self.clicks
        if item.get("nw"):  # its size is known from now on, also when the page takes it out of memory again
            now.item = item
            if not item["link"] and max(item["nw"], item["nh"]) <= ICON_EDGE:
                self._icons.add(normalize_image_url(item["current"] or item["src"] or "", item["base"]) or "")
        return now.address

    def _was_placeholder(self, s: _Shown) -> bool:
        """Whether a later picture of the same element surely is the one that `s` was there for. One that came while it
        was out of view can as well be a placeholder, put back once `s` was out of view, or the next of a slideshow:
        only a data attribute of `s` tells. (One with the same address isn't looked at: `read` knows what is the same,
        also when the two lead elsewhere.)"""
        t = s.then
        while t is not None:
            if t.address not in (s.address, *self._shared) and t.address[:5] != "data:" and (
                t.seen or t.address in s.says
            ):
                return True
            t = t.then
        return False

    def read(self, page_url: str, prefer_originals: bool = True) -> tuple[list[ImageCandidate], list[str]]:
        """extract_candidates of all of it. Asked for several times between two looks: the answer is kept until then."""
        asked = (page_url, prefer_originals, self.baseline is not None)
        if self._answer is None or self._answer[0] != asked:
            self._answer = asked, self._read_all(page_url, prefer_originals)
        images, links = self._answer[1]
        return [*images], [*links]

    def _read_all(self, page_url: str, prefer_originals: bool) -> tuple[list[ImageCandidate], list[str]]:
        base = (self.baseline or self.last)["base"]
        # Shared by all that is read here: a picture that an earlier read has is left out, and none changes an earlier
        # one. Where only its thumbnail is known (it is the page's cover too), the full-size one it leads to is added.
        seen: set[str] = set()

        def read(what: dict) -> tuple[list[ImageCandidate], list[str]]:
            bgs = what.get("bgs", [])
            return extract_candidates({
                "base": base, "imgs": what.get("imgs", []), "og": what.get("og", []),
                "bgs": list(dict.fromkeys(i["bg"] for i in bgs)),
                "tiles": [i for i in bgs if i.get("link") or i.get("full")],
                "links": list(dict.fromkeys(i["href"] for i in what.get("links", []))),
            }, page_url, prefer_originals, seen, self._addresses)

        images, links = read(self.baseline) if self.baseline else ([], [])
        last, last_links = read(self.last)
        shown = [s for el in self._elements.values() for s in el["all"].values() if s.order]
        shown = [s.item for s in sorted(shown, key=lambda s: s.order) if not self._was_placeholder(s)]
        more: list[ImageCandidate] = []
        for i in shown:  # one by one: read together, all backgrounds would be behind the others
            if "href" not in i:
                more += read({"imgs" if "nw" in i else "bgs": [i]})[0]
        files, more_links = read({"links": [i for i in shown if "href" in i]})  # after the page's own pictures
        images += [c for c in more + files if c.short_edge != 1]  # no 1x1 spacer
        return images + last, list(dict.fromkeys(links + more_links + last_links))

    def count(self, candidates: list[ImageCandidate]) -> int:
        """How many of `read` are pictures, not icons without a link."""
        return sum(self._icons.isdisjoint(c.urls) for c in candidates)


class PressGuard:
    """Stands between the page and the network from just before the first press until the page is closed:
    - the page itself can't leave, and nothing a window it opens asks for goes out. The window gets an empty page: with
      no answer at all Playwright tells of it only when the browser closes, and until then nobody could close it;
    - with `allowed` (Respect robots.txt), what the page fetches or sends (a beacon) is asked about first, each redirect
      hop too. That takes a CDP session of its own: context.route does not see where a redirect goes, and neither sees
      a shared worker (NO_SHARED_WORKER_JS).
    Pictures the page shows are not asked about here, as without a press; their download is."""

    def __init__(self, context: BrowserContext, page: Any, more: LoadMore):
        self._context, self._page, self._more = context, page, more
        self.on = False
        self._tasks: set[asyncio.Task] = set()

    async def start(self) -> None:
        self.on = True
        self._page.on("popup", self._close_popup)
        await self._context.route("**/*", self._net)
        if self._more.allowed is None:
            return
        cdp = await self._context.new_cdp_session(self._page)

        def paused(ev: dict[str, Any]) -> None:
            task = asyncio.ensure_future(self._decide(cdp, ev))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

        cdp.on("Fetch.requestPaused", paused)
        await cdp.send("Fetch.enable", {"patterns": [
            {"urlPattern": "*", "resourceType": kind, "requestStage": "Request"} for kind in ("XHR", "Fetch", "Ping")
        ]})

    async def stop(self) -> None:
        """The CDP session is not touched: it ends with the page, and a page whose close hung is still asked about."""
        if not self.on:
            return
        self.on = False
        try:
            self._page.remove_listener("popup", self._close_popup)
            async with asyncio.timeout(PAGE_CLOSE_TIMEOUT_S):
                await self._context.unroute("**/*", self._net)
        except (TimeoutError, KeyError, PlaywrightError) as e:  # the page or the browser is already gone
            log.info("letting go of a page's requests failed: %s: %s", type(e).__name__, e)

    async def _close_popup(self, popup: Any) -> None:
        try:
            await popup.close()
        except PlaywrightError:  # closed already (runs._on_context_page does it too)
            pass

    async def _net(self, route: Any) -> None:
        try:
            if not self.on:
                await route.fallback()
                return
            request = route.request
            try:
                frame = request.frame
                page = frame.page
            except PlaywrightError:  # a window that is only just opening
                frame = page = None
            moves = request.is_navigation_request()
            if page != self._page and moves:
                log.info("a press would have opened a window at %s; closed", request.url[:200])
                await route.fulfill(status=200, content_type="text/html", body="")
            elif page != self._page or (moves and frame == page.main_frame):
                log.info("a press would have opened %s; not opened", request.url[:200])
                await route.abort("aborted")  # as a navigation the page itself has called off: it stays as it is
            else:
                await route.continue_()
        except PlaywrightError:  # the page or the context is already gone
            pass

    async def _decide(self, cdp: Any, ev: dict[str, Any]) -> None:
        rid = ev.get("requestId", "")
        url = (ev.get("request") or {}).get("url", "")
        try:
            ok = await self._more.allowed(url)
            if not ok and self._more.refused is not None:
                self._more.refused(url)
        except Exception as e:  # noqa: BLE001 - an address nobody can read: not asked for, never left hanging
            log.info("could not ask robots.txt about %s: %s", url[:200], type(e).__name__)
            ok = False
        try:
            if ok:
                await cdp.send("Fetch.continueRequest", {"requestId": rid})
            else:
                await cdp.send("Fetch.failRequest", {"requestId": rid, "errorReason": "BlockedByClient"})
        except PlaywrightError:  # the page is already gone
            pass


class PageError(Exception):
    """The page could not be loaded. Fails only that page."""


class RiskyAddress(Exception):
    """A signed-in request would have gone (straight or through a redirect) to an address that could sign the user
    out or change the account (urls.risky_link). `url` is that address."""

    def __init__(self, url: str):
        super().__init__(f"it leads to {url[:200]}, which could sign you out or change your account; not opened")
        self.url = url


class RobotsBlocked(Exception):
    """With Respect robots.txt on, a redirect led to an address the robots.txt there rules out. `url` is that address."""

    def __init__(self, url: str):
        super().__init__(f"it redirects to {url[:200]}, which robots.txt rules out; not downloaded")
        self.url = url


MAX_REDIRECTS = 20  # as Playwright's own default for context.request


def redirect_target(url: str, status: int, headers: dict[str, str]) -> str | None:
    """Where a 3xx answer sends the request (absolute), or None when it is not a redirect. The Location header is read
    as a browser reads it (urls.whatwg_clean: `\\logout` is `/logout`). ValueError for one that cannot be read."""
    loc = headers.get("location")
    if not (300 <= status < 400) or status == 304 or not loc:
        return None
    try:
        loc = loc.encode("latin-1").decode("utf-8")  # header bytes arrive as Latin-1; browsers read them as UTF-8
    except UnicodeError:
        pass
    loc = whatwg_clean(loc)
    if not loc:  # only spaces or control characters: not a redirect to the same address over and over
        raise ValueError("an empty Location")
    target = resolve_url(url, loc)
    p = urlsplit(target)
    p.port  # noqa: B018 - raises ValueError for a port that is not a number
    return target


async def guarded_get(
    api: Any, url: str, guard: Callable[[str], bool] | None, allowed: Callable[[str], Awaitable[bool]] | None = None,
    **kwargs: Any,
) -> Any:
    """api.get(url) (context.request), with redirects followed here instead of by Playwright, so that no hop goes to
    an address `guard` refuses (RiskyAddress), nor is redirected to one `allowed` (robots.txt) says no to
    (RobotsBlocked; the caller has checked `url` itself). Other errors are Playwright's. The caller disposes the
    answer. `timeout` (ms) is for all hops together, as Playwright's own is; asking `allowed` doesn't count."""
    left = kwargs.pop("timeout", None)
    out_of_time = False
    for hop in range(MAX_REDIRECTS + 1):
        if guard is not None and guard(url):
            raise RiskyAddress(url)
        if hop and allowed is not None and not await allowed(url):
            raise RobotsBlocked(url)
        if left:
            kwargs["timeout"] = left
        asked_at = time.monotonic()
        resp = await api.get(url, max_redirects=0, **kwargs)
        if left:
            left -= (time.monotonic() - asked_at) * 1000
            out_of_time = left <= 0
        try:
            target = redirect_target(url, resp.status, resp.headers)
        except ValueError:  # a Location nobody can read: a failed fetch, never an exception past the caller
            target = ""
        if target is None:
            return resp
        try:
            await resp.dispose()
        except PlaywrightError:  # pragma: no cover - the context is closing
            pass
        if not target:
            raise PlaywrightError("redirected to an address that cannot be read")
        if not target.startswith(("http://", "https://")):
            raise PlaywrightError(f"redirected to an unsupported address: {target[:200]}")
        if out_of_time:
            raise PlaywrightError("the redirects took longer than the download timeout")
        url = target
    raise PlaywrightError(f"more than {MAX_REDIRECTS} redirects")


@dataclass(frozen=True)
class ImageCandidate:
    """`urls` is tried in order: guessed full-size originals first (`guesses` of them), then the address
    the page uses, then possibly the copy the browser actually showed, as a backup."""

    url: str  # absolute http(s) or data: URL
    page: str  # page it was found on (used as Referer)
    short_edge: int | None = None  # rendered natural size if known, for skipping tiny images early
    fallbacks: tuple[str, ...] = ()  # tried in order if `url` fails
    guesses: int = 0  # how many of `urls`, from the front, are guessed originals the page never used
    # The picture file the page points to for the image, when that is one of its guesses: what it links to, else its
    # first full-size attribute (data-full, data-zoom-image, ...). `url` itself on such a file that is a candidate
    # alone (`link_alone`: a plain text link, or an image that is an icon or placeholder other links share).
    linked: str | None = None

    @property
    def urls(self) -> tuple[str, ...]:
        return (self.url, *self.fallbacks)

    @property
    def ids(self) -> tuple[str, ...]:
        """The guesses and the page's own address: what makes two candidates the same image. The backup
        is left out, since unrelated images can share one (a lazy loader's placeholder)."""
        return self.urls[: self.guesses + 1]

    @property
    def link_alone(self) -> bool:
        return not self.guesses and self.linked == self.url


@dataclass
class PageResult:
    url: str  # final URL after redirects
    images: list[ImageCandidate]
    links: list[str]  # normalized absolute page URLs, not yet filtered for site/robots
    next: str | None = None  # the page's "next page" link (next_page_link), not yet filtered either
    clicks: int = 0  # how often a Load more button was pressed
    # Presses added at least half as many pictures as there were, while `next` stayed what it was at first: most likely
    # they are the ones it leads to. Fewer can be a box of related pictures.
    next_loaded: bool = False


# A lazy-load attribute that is only a switch (data-lazy="true", data-original="1"), not an address.
_FLAG = re.compile(
    r"\s*(?:true|false|yes|no|on|off|lazy|lazyload|lazyloaded|loaded|auto|none|null|undefined|\d+)?\s*", re.IGNORECASE
)
_W_SET = re.compile(r"\s\d+w\s*(?:,|$)", re.IGNORECASE)  # a srcset with widths
# A WIDTHxHEIGHT in a file name (photo-1024x768.jpg, wall_1920x1080.jpg), with the separator in front of it. Three
# digits at least: episode-10x12 and bolt-12x30 are not picture sizes.
_NAME_SIZE = re.compile(r"[-_ .]?(?<![0-9a-z])(\d{3,5})x(\d{3,5})(?![0-9a-z])", re.IGNORECASE)
# Nothing says that such a link is a resized copy, so no original is guessed for it from its name alone.
_SMALL_NUMBERS = re.compile(r"(?<![0-9])\d{1,2}x\d{1,2}\.\w+$", re.IGNORECASE)
_WIKI_FILE_PAGE = re.compile(r"/(?:file|image):", re.IGNORECASE)  # /wiki/File:Cat.jpg is a page about a picture


def _better_than_shown(
    i: dict, sets: list[str], shown: str, base: str, image_url: Callable = normalize_image_url
) -> str | None:
    """The largest copy of an image the browser really loaded. Widths (`w`) compare across all sources, but `1x` or
    no descriptor doesn't: a phone's <source> says 1x like the desktop's. So such entries count only when they are in
    the set the browser picked from, or belong to a wider screen than ours."""
    wide = [s for s in sets if _W_SET.search(s)]
    wider = [s for s in i.get("wider", []) if s not in wide][:1]  # what the widest screen would show
    own: list[str] = []
    density = 1000.0  # of the shown entry, as parse_srcset scores it
    for s in sets:
        for u, score in parse_srcset(s):
            if image_url(u, base) == shown:
                own.append(s)
                density = score
                break
    if any(s in wide for s in own):
        return best_from_srcsets(wide + wider)
    if wider:
        return best_from_srcsets(wider)
    if not own and i.get("srcset"):  # shown is the plain src, which is the 1x entry of the img's own srcset
        own = [i["srcset"]]
    best = max(((s, u) for o in own for u, s in parse_srcset(o) if not is_svg_url(u)), default=(0.0, shown))
    if best[0] <= density:
        best = (density, shown)
    if density <= 0:  # the page says "0x": it tells nothing about the size
        return best[1]
    pixels = i["nw"] * best[0] / density  # naturalWidth is already divided by the shown entry's density
    if any(score > pixels for s in wide for _, score in parse_srcset(s)):
        return best_from_srcsets(wide)
    return best[1]


def _pick_img(
    i: dict, base: str, image_url: Callable = normalize_image_url
) -> tuple[str | None, int | None, str | None]:
    """(url, size hint, backup): the largest srcset candidate, else the lazy-load attribute, else what
    the browser shows. An image the browser loaded without a lazy loader goes through _better_than_shown.
    The natural size is only a reliable hint when the shown image is the one we picked. When it isn't, the shown
    copy is the backup if the browser really loaded it (bigger than a 1x1 placeholder), in case the picked URL
    turns out to be broken or in a format we can't read."""
    shown = image_url(i.get("current") or i.get("src") or "", base)
    dsrcs = i.get("dsrc") or []
    dsrc = next((d for d in ([dsrcs] if isinstance(dsrcs, str) else dsrcs) if not _FLAG.fullmatch(d)), None)
    dsrcset = i.get("dsrcset")
    if dsrcset and _FLAG.fullmatch(dsrcset):
        dsrcset = None
    sets = [s for s in (dsrcset, i.get("srcset"), *i.get("pic", [])) if s]
    best = best_from_srcsets(sets)
    # A data: picture in srcset next to a lazy-load address is the loader's placeholder.
    picked = dsrc if dsrc and best and best[:5].lower() == "data:" else best or dsrc
    url = image_url(picked, base) if picked else None
    if not url:
        hint = min(i["nw"], i["nh"]) if i.get("nw") and i.get("nh") else None
        return shown, hint, None
    loaded = (i.get("nw") or 0) > 1 and (i.get("nh") or 0) > 1
    if (
        loaded and shown and sets and not (dsrc or dsrcset or i.get("lazypic"))
        and not shown.startswith("data:") and not is_svg_url(shown)
    ):
        better = image_url(_better_than_shown(i, sets, shown, base, image_url) or "", base)
        if better == shown:
            return shown, None, url if url != shown and not url.startswith("data:") else None
        url = better or url
    backup = shown if shown and shown != url and loaded and not shown.startswith("data:") else None
    return url, None, backup


def _picture_links(hrefs: Iterable[str], base: str, image_url: Callable = normalize_image_url) -> list[str]:
    """The links that lead straight to a picture file, in page order. Links that differ only in a size in the file
    name are one picture: the largest is kept (a name without a size counts as the original)."""
    best: dict[str, tuple[float, str]] = {}
    for href in hrefs:
        u = image_url(href, base)  # not normalize_page_url: that strips query parameters
        if not u or u[:5].lower() == "data:" or not looks_like_image_file(u) or is_svg_url(u):
            continue
        p = urlsplit(u)
        if p.path.lower().endswith((".tif", ".tiff")) or _WIKI_FILE_PAGE.search(unquote(p.path)):
            continue
        folder, _, name = p.path.rpartition("/")
        sizes = [int(w) * int(h) for w, h in _NAME_SIZE.findall(name)]
        size = float(max(sizes)) if sizes else float("inf")
        key = urlunsplit((p.scheme, p.netloc, f"{folder}/{_NAME_SIZE.sub('', name)}", p.query, ""))
        if key not in best or size > best[key][0]:
            best[key] = (size, u)
    return [u for _, u in best.values()]


def extract_candidates(
    raw: dict, page_url: str, prefer_originals: bool = True, seen: set[str] | None = None,
    addresses: _Addresses | None = None,
) -> tuple[list[ImageCandidate], list[str]]:
    """With prefer_originals, each image is first tried at its full-size original: the image file its
    <a> links to, the address in a full-size attribute, or the URL with the site's resize markers removed (see
    urls.original_candidates). Plain links to picture files are candidates too. `seen`: addresses of pictures that are
    known already (Collected.read); the ones found here are added to it. `addresses`: what was worked out before for the
    same page (Collected.read)."""
    base = raw.get("base") or page_url
    seen = set() if seen is None else seen
    image_url, page_link, originals = (
        (addresses.image, addresses.page, addresses.originals) if addresses
        else (normalize_image_url, normalize_page_url, original_candidates)
    )
    images: list[ImageCandidate] = []
    # Links (or full-size attributes) of images that share an address already taken (an icon, a spacer): each still
    # leads to its own picture. Added last: a thumbnail further down with the same link is the better candidate (it has
    # a copy to fall back on). {the address: the image's other full-size addresses}
    shared_links: dict[str, tuple[str, ...]] = {}

    def picture_link(link: str | None) -> str | None:
        if not prefer_originals or is_svg_url(link) or (link and not looks_like_image_file(link)):
            return None
        return link

    def full_addresses(values: Iterable[str], base: str) -> tuple[str, ...]:
        out: dict[str, None] = {}
        for v in values if prefer_originals else ():
            u = None if _FLAG.fullmatch(v) else image_url(v, base)
            if u and looks_like_image_file(u) and not is_svg_url(u):
                out[u] = None
        return tuple(out)

    def add(
        url: str | None, hint: int | None = None, link: str | None = None, backup: str | None = None,
        extras: tuple[str, ...] = (),
    ) -> None:
        if backup and is_svg_url(url) and not is_svg_url(backup):
            url, backup = backup, None  # the picked copy is a vector image: use the raster one the browser showed
        if not url or is_svg_url(url):
            return
        if is_svg_url(backup):
            backup = None
        link = picture_link(link)
        own = tuple(dict.fromkeys(([link] if link else []) + list(extras)))  # what the page points to, best first

        def keep_for_later() -> None:
            if own:
                shared_links.setdefault(own[0], own[1:])

        if url in seen:
            keep_for_later()
            return
        # A full-size attribute another picture already has (two pictures in one <a data-full>, a "no picture" file)
        # must not make this one a copy of that: it keeps its own address.
        extras = tuple(u for u in extras if u not in seen)
        own = tuple(dict.fromkeys(([link] if link else []) + list(extras)))
        guesses: list[str] = []
        if prefer_originals:
            # Known resize patterns first: a linked ".jpg" can also be a page (e.g. Wikipedia's File: pages).
            guesses = [*originals(url)]  # added to here
            guesses += [u for u in own if u != url and u not in guesses]
        backups = (backup,) if backup and backup != url and backup not in guesses else ()
        if guesses:
            # The displayed size says nothing about the original's, so don't skip on it.
            cand = ImageCandidate(guesses[0], page_url, None, (*guesses[1:], url, *backups), len(guesses),
                                  next((u for u in own if u in guesses), None))
        else:
            cand = ImageCandidate(url, page_url, hint, backups)
        if cand.url in seen:
            keep_for_later()
            return
        seen.update(cand.ids)
        images.append(cand)

    for i in raw.get("imgs", []):
        its_base = i.get("base") or base  # (see SNAPSHOT_JS)
        url, hint, backup = _pick_img(i, its_base, image_url)
        add(url, hint, image_url(i["link"], its_base) if i.get("link") else None, backup,
            full_addresses(i.get("full", []), its_base))
    # Before the plain backgrounds, or their `url in seen` check would lose the link. A tile that points to no picture
    # file is left to that loop, so the order there stays as it was.
    for t in raw.get("tiles", []) if prefer_originals else []:
        found = css_urls(t["bg"])
        link = picture_link(image_url(t["link"], base) if t.get("link") else None)
        extras = full_addresses(t.get("full", []), t.get("base") or base)
        if len(found) == 1 and (link or extras):
            add(image_url(found[0], base), None, link, None, extras)
    for bg in raw.get("bgs", []):
        for u in css_urls(bg):
            add(image_url(u, base))
    for u in raw.get("og", []):
        add(image_url(u, base))

    for link, others in shared_links.items():
        if link not in seen:
            seen.add(link)
            images.append(ImageCandidate(link, page_url, fallbacks=others, linked=link))

    # Plain (text) links to picture files, last so they can't crowd the page's own pictures out of Max images.
    for u in _picture_links(raw.get("links", []), base, image_url) if prefer_originals else []:
        guesses = [] if _SMALL_NUMBERS.search(urlsplit(u).path) else originals(u)
        if u in seen or any(g in seen for g in guesses):
            continue  # a picture on the page, or another size of one, already has it
        if guesses:
            cand = ImageCandidate(guesses[0], page_url, None, (*guesses[1:], u), len(guesses))
        else:
            cand = ImageCandidate(u, page_url, linked=u)
        seen.update(cand.ids)
        images.append(cand)

    links: list[str] = []
    seen_links: set[str] = set()
    for href in raw.get("links", []):
        u = page_link(href, base)
        if u and u not in seen_links:
            seen_links.add(u)
            links.append(u)
    return images, links


# Link texts (or aria-label, title) that mean "the next page", once any arrow around them is taken off.
_NEXT_LABELS = frozenset({
    "next", "next page", "go to next page", "older posts", "older entries", "older",
    "load more", "load more images", "load more photos", "load more results", "show more results",
})
_NEXT_CLASSES = frozenset({"next", "next-page", "pagination-next"})
_TRAILING_ARROWS = re.compile(r"(?:\s*(?:->|[>\u203a\u00bb\u2192\u276f\u25b8\u25b6\u27e9]))+$")
_LEADING_ARROWS = re.compile(r"^(?:(?:<-|[<\u2039\u00ab\u2190])\s*)+")  # WordPress: "\u00ab Older posts"
_LAST = re.compile(r"\blast\b", re.IGNORECASE)  # "Last page" often carries the same arrows and classes


def next_page_link(raw: dict, base: str, page_url: str) -> str | None:
    """The link to the next page of a listing, or None. From the surest sign to the weakest: rel=next; the link's
    text, aria-label or title says so; rel=next on a link with other words ("Next article"); a single right angle; a
    "next" class; a double angle or an arrow (which on some sites means "last page"). Except for rel=next, links in
    calendars and slideshows are not looked at."""
    current = page_key(page_url)
    found: tuple[int, str] | None = None
    for n in raw.get("nexts", []):
        words = [" ".join((n.get(k) or "").split()).lower() for k in ("text", "label", "title")]
        says_next = any(_LEADING_ARROWS.sub("", _TRAILING_ARROWS.sub("", w)) in _NEXT_LABELS for w in words)
        classes = set((n.get("cls") or "").lower().split())
        if "next" in (n.get("rel") or "").lower().split():
            # Without letters (<link rel=next>, an arrow, a page number) there is nothing that says otherwise.
            rank = 1 if says_next or not any(c.isalpha() for c in words[0]) else 3
        elif n.get("widget") or any(_LAST.search(w) for w in words):
            continue
        elif says_next:
            rank = 2
        elif words[0] in (">", "\u203a"):
            rank = 4
        elif _NEXT_CLASSES & classes:
            rank = 5
        elif words[0] in ("\u00bb", "\u2192") and "last" not in classes:
            rank = 6
        else:
            continue
        u = normalize_page_url(n.get("href") or "", base)
        # The same page is a "#" link: a slideshow's button, or a disabled control on the last page.
        if not u or not looks_like_page(u) or page_key(u) == current:
            continue
        if found is None or rank < found[0]:
            found = (rank, u)
    return found[1] if found else None


_MOVED_ON = "context was destroyed"  # in Playwright's error when the page navigates while a script runs in it
_OLD_HANDLE = "in the context they were created"  # and when it did before a script was given something of the old page


async def _address_now(page: Any) -> str:
    """The address of the page after it moved on. For a few milliseconds the old page can still be the one that
    answers, with the same error; the caller limits how long this may take."""
    while True:
        try:
            return await page.evaluate("location.href")
        except PlaywrightError as e:
            if _MOVED_ON not in str(e):
                raise
        await asyncio.sleep(0.1)


async def _collect(
    page: Any, found: Collected, guard: PressGuard, more: LoadMore, max_scroll_steps: int, born: float,
    more_time: Callable[[], None], candidates: Callable[[], list[ImageCandidate]], may_press: bool,
) -> None:
    """Scrolls to the bottom, keeping what each step shows in `found`, then back to the top, as a search without Load
    more does: what the page shows there is the baseline. Then it presses Load more and scrolls on, until there is no
    button left, they add nothing, a cap is reached or `more.enough` says so. `more_time` is called once
    there is something to keep: until then the page has the usual time. Errors are Playwright's; the caller tells what
    they mean."""

    def read(what: Callable[[], Any]) -> Any:
        try:
            return what()
        except Exception as e:  # noqa: BLE001 - as at the end of load_page: it costs this page, never the whole search
            log.exception("could not read what a page shows")
            raise PageError(f"could not read the page's pictures and links ({type(e).__name__})") from e

    async def look(wait_js: str, ms: int) -> bool:
        await page.evaluate(wait_js, ms)
        snap = await page.evaluate(SNAPSHOT_JS)
        if snap["born"] != born:
            raise PlaywrightError(f"the page moved on by itself: {_MOVED_ON}")
        raw = snap["raw"]
        return read(lambda: found.add(json.loads(raw) if isinstance(raw, str) else raw))

    def pictures() -> int:
        return read(lambda: found.count(candidates()))

    async def to_the_bottom() -> None:
        for _ in range(max_scroll_steps):
            if await page.evaluate(STEP_JS):
                break
            await look(NEAR_DONE_JS, LOAD_MORE_STEP_MS)
        await look(IMAGES_DONE_JS, IMAGES_WAIT_MS)

    async def enough() -> bool:
        try:
            return more.enough is not None and await more.enough(candidates())
        except Exception:  # noqa: BLE001 - markup nobody thought of: load_page reads it once more, and says so
            log.exception("could not count the pictures of a page")
            return True

    async def find(worked: bool) -> bool:
        since = quiet = time.monotonic()
        latest = since + max(LOAD_MORE_WAIT_S, LOAD_MORE_BACK_S)
        busy = False  # the button is there but can't be pressed: the pictures so far can be stand-ins for the real ones
        while True:
            now = time.monotonic()
            wait = worked and now < (latest if busy else min(latest, quiet + LOAD_MORE_BACK_S))
            answer = await page.evaluate(FIND_MORE_JS, {"state": state, "wait": wait})
            if answer not in ("wait", "busy"):
                break
            busy = answer == "busy"
            await asyncio.sleep(0.2)
            if await look(NEAR_DONE_JS, LOAD_MORE_STEP_MS):
                quiet = time.monotonic()  # more is still coming in
        if worked and answer != "ready":
            await to_the_bottom()  # what came in while the button was waited for
        return answer == "ready"

    async def added(before: int) -> bool:
        until = time.monotonic() + LOAD_MORE_WAIT_S
        while time.monotonic() < until:
            await asyncio.sleep(0.2)
            if await look(NEAR_DONE_JS, LOAD_MORE_STEP_MS) and pictures() > before:
                return True
        # A list that only fills in what is in view may have grown below it.
        await page.evaluate(STEP_JS)
        return await look(NEAR_DONE_JS, LOAD_MORE_STEP_MS) and pictures() > before

    await look(NEAR_DONE_JS, LOAD_MORE_STEP_MS)
    more_time()
    await asyncio.sleep(LOAD_MORE_START_S)
    await look(NEAR_DONE_JS, LOAD_MORE_STEP_MS)
    await to_the_bottom()
    await page.evaluate(TO_THE_TOP_JS)
    await look(IMAGES_DONE_JS, IMAGES_WAIT_MS)
    found.baseline = found.last
    if not may_press:
        return
    await page.evaluate(TO_THE_END_JS)  # some pages have the button only there
    state = await page.evaluate_handle(NEW_STATE_JS)
    worked = False
    while found.clicks < LOAD_MORE_MAX_CLICKS and found.clicks - found.useful < LOAD_MORE_MAX_USELESS:
        if await enough() or not await find(worked):
            return
        if not guard.on:
            try:
                await guard.start()
            except PlaywrightError as e:  # nothing is pressed without it
                log.warning("could not watch what a press does, so none is made: %s", str(e).splitlines()[0])
                return
        if (await page.evaluate(WHERE_JS))["born"] != born:  # `state` may have been made in the new page already
            raise PlaywrightError(f"the page moved on by itself: {_MOVED_ON}")
        if not found.clicks:
            await look(NEAR_DONE_JS, LOAD_MORE_STEP_MS)  # a list can show other pictures here than at the top
            found.at_first = pictures()
        before, there = pictures(), {u for u in found.there if u[0] != "links"}
        found.clicks += 1
        await page.evaluate(PRESS_JS, state)
        worked = await added(before)
        if worked:
            found.useful += 1
            if 2 * len(there - found.there) > len(there):
                # The press has replaced the list: the new pictures begin further up.
                await page.evaluate(TO_THE_TOP_JS)
                await look(NEAR_DONE_JS, LOAD_MORE_STEP_MS)
            await to_the_bottom()
        else:
            await page.evaluate(USELESS_JS, state)


async def load_page(
    context: BrowserContext,
    url: str,
    timeout_s: float,
    max_scroll_steps: int,
    prefer_originals: bool = True,
    keep: Callable[[str], bool] | None = None,
    on_page: Callable[[Any], Awaitable[None]] | None = None,
    load_more: LoadMore | None = None,
) -> PageResult:
    """`keep(final_url)` False (a redirect left the crawl): the page is returned empty, without the
    scrolling and waiting, which are the slow part. `on_page(page)` (a signed-in crawl's
    request guard) is awaited before the page loads anything; when it raises, the page is closed and not
    loaded (PageError). `load_more`: Load more buttons are pressed (_collect); what the time limit, an error after the
    first press, or a page that keeps moving on cuts off is returned as far as it got."""
    page = await context.new_page()
    found = Collected()
    guard = PressGuard(context, page, load_more) if load_more is not None else None
    try:
        if on_page is not None:
            await on_page(page)
        try:
            if load_more is not None and load_more.allowed is not None:
                await page.add_init_script(NO_SHARED_WORKER_JS)
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_s * 1000)
        except PlaywrightError as e:
            raise PageError(f"load failed: {str(e).splitlines()[0]}") from e
        if resp is not None:
            if resp.status >= 400:
                raise PageError(f"HTTP {resp.status}")
            try:
                ctype = (await resp.all_headers()).get("content-type", "").lower()
            except PlaywrightError as e:  # the tab went away
                raise PageError(f"load failed: {str(e).splitlines()[0]}") from e
            if ctype and "html" not in ctype:
                raise PageError(f"not a web page ({ctype.split(';')[0]})")
        final = normalize_page_url(page.url) or url
        if keep is not None and not keep(final):
            return PageResult(final, [], [])

        # evaluate() has no timeout of its own: a page whose script never yields would hold the crawl
        # forever. The scroll takes at most ~0.75 s a step, the image wait 1.5 s. (asyncio.timeout, not
        # wait_for: on Python 3.11 wait_for can swallow a Cancel that arrives as the script finishes.)
        budget = timeout_s + 0.75 * max_scroll_steps + IMAGES_WAIT_MS / 1000
        try:
            async with asyncio.timeout(budget) as limit:
                extra = limit.when() + LOAD_MORE_BUDGET_S  # given once, however often the page moves on
                for attempt in (1, 2, 3):
                    try:
                        found.clear()  # what a page showed that has moved on since
                        if attempt > 1:
                            # The page moved on by itself (a meta refresh, a delayed script): read the page it went
                            # to. Its address is asked of the page: page.url may still be the old one here.
                            final = normalize_page_url(await _address_now(page)) or url
                            if keep is not None and not keep(final):
                                return PageResult(final, [], [])
                            await page.wait_for_load_state("domcontentloaded")
                        if load_more is not None:
                            here = await page.evaluate(WHERE_JS)
                            # Fixed from here on: a page that writes ?page=2 into its address while it grows is still
                            # the page it was.
                            final = normalize_page_url(here["href"]) or url
                            if keep is not None and not keep(final):
                                return PageResult(final, [], [])
                            await _collect(
                                page, found, guard, load_more, max_scroll_steps, here["born"],
                                lambda: limit.reschedule(extra),
                                lambda: found.read(final, prefer_originals)[0],
                                # a page a redirect led to is asked about after this; its buttons are not pressed before
                                load_more.allowed is None or await load_more.allowed(final),
                            )
                            break
                        await page.evaluate(SCROLL_JS, max_scroll_steps)
                        await page.evaluate(IMAGES_DONE_JS, IMAGES_WAIT_MS)
                        raw = await page.evaluate(EXTRACT_JS)
                        break
                    except PlaywrightError as e:
                        moved = _MOVED_ON in str(e) or _OLD_HANDLE in str(e)
                        # (A page can move on for ever: one that loads itself again every second.)
                        if found.last is not None and (found.clicks or moved and attempt == 3):
                            log.info("%s: used as far as it got: %s", final[:200], str(e).splitlines()[0])
                            break
                        if attempt == 3 or not moved:
                            raise
        except TimeoutError as e:
            if found.last is None:
                raise PageError(f"page scripts did not finish within {budget:.0f} s") from e
            log.info("%s: the time for one page is up after %d presses of Load more", final[:200], found.clicks)
        except PlaywrightError as e:
            raise PageError(f"page script failed: {str(e).splitlines()[0]}") from e
        if load_more is None:
            final = normalize_page_url(page.url) or url  # scripts can change the address (history.pushState)
        else:
            raw = found.last
        try:
            if load_more is None:
                images, links = extract_candidates(raw, final, prefer_originals)
            else:
                images, links = found.read(final, prefer_originals)
            next_page = next_page_link(raw, raw.get("base") or final, final)
            first_next = found.baseline and next_page_link(found.baseline, found.baseline["base"], final)
            next_page = next_page or first_next or None  # a press can take the link away
            next_loaded = (
                bool(found.useful and next_page)
                and next_page == first_next
                and 2 * (found.count(images) - found.at_first) >= found.at_first
            )
        except Exception as e:  # noqa: BLE001 - markup nobody thought of: it costs this page, never the whole search
            log.exception("could not read the pictures and links of %s", final[:200])
            raise PageError(f"could not read the page's pictures and links ({type(e).__name__})") from e
        return PageResult(final, images, links, next_page, found.clicks, next_loaded)
    finally:
        # Bounded like the context and browser closes (runs.close_quietly): a hung renderer must not hang the run.
        try:
            async with asyncio.timeout(PAGE_CLOSE_TIMEOUT_S):
                await page.close()
        except TimeoutError:
            log.warning("closing a page did not finish within %.0f s; leaving it", PAGE_CLOSE_TIMEOUT_S)
        except PlaywrightError as e:  # already gone
            log.info("closing a page failed: %s", str(e).splitlines()[0] if str(e) else e)
        finally:
            if guard is not None:
                await guard.stop()


_PCT = re.compile(r"%([0-9A-Fa-f]{2})")
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


def _normalize_pct(s: str) -> str:
    """RFC 9309 matching form: non-ASCII characters percent-encoded, %XX in upper case, and %XX of an
    unreserved character turned back into the character (so /%7Efoo and /~foo are one path)."""
    s = quote(s, safe="%" + "".join(_UNRESERVED) + ":/?#[]@!$&()*+,;=")  # ' is sent as %27

    def one(m: re.Match) -> str:
        ch = chr(int(m.group(1), 16))
        return ch if ch in _UNRESERVED else "%" + m.group(1).upper()

    return _PCT.sub(one, s)


def _wild_match(compiled: tuple[list[str], bool], target: str) -> bool:
    """Does `target` start with the pattern (its literal parts in order, `*` between them), and end with it
    when anchored? Each part is found leftmost after the previous one, which is enough for `*`-only
    patterns and never backtracks: at most one str.find per part."""
    parts, anchored = compiled
    first, *rest = parts
    if not rest:  # no `*`
        return target == first if anchored else target.startswith(first)
    if not target.startswith(first):
        return False
    pos = len(first)
    *middle, last = rest
    for part in middle:
        i = target.find(part, pos)
        if i < 0:
            return False
        pos = i + len(part)
    if anchored:
        return len(target) - len(last) >= pos and target.endswith(last)
    return target.find(last, pos) >= 0


class RobotsRules:
    """The "*" group of one robots.txt, matched the way RFC 9309 says: the longest matching pattern wins,
    Allow wins a tie, `*` matches any run of characters, a final `$` anchors the end. Patterns are compared
    with the URL's path plus query. (Python's RobotFileParser has no wildcards and takes the first match.)"""

    def __init__(self, text: str = "", *, disallow_all: bool = False):
        self.disallow_all = disallow_all
        self._rules: list[tuple[bool, int, tuple[list[str], bool]]] = []  # (allow, pattern length, compiled)
        self._delay: float | None = None
        if text:
            self._parse(text)

    def _parse(self, text: str) -> None:
        in_star = False  # inside a group that names "*"
        group_open = False  # the last line was a User-agent line, so the next one joins that group
        for line in text.lstrip("\ufeff").splitlines():
            line = line.split("#", 1)[0].strip()
            field, sep, value = line.partition(":")
            if not sep:
                continue
            field, value = field.strip().lower(), value.strip()
            if field == "user-agent":
                if not group_open:
                    in_star = False
                group_open = True
                in_star = in_star or value == "*"
                continue
            group_open = False
            if not in_star:
                continue
            if field in ("allow", "disallow"):
                if value:  # an empty Disallow allows everything: no rule
                    # Specificity is the length of the normalized pattern, so /%61 and /a weigh the same.
                    self._rules.append((field == "allow", len(_normalize_pct(value)), self._compile(value)))
            elif field == "crawl-delay":
                try:
                    self._delay = float(value)
                except ValueError:
                    pass

    @staticmethod
    def _compile(pattern: str) -> tuple[list[str], bool]:
        """(the literal parts between the `*`s, anchored at the end). Matched by _wild_match, not a regex:
        a site's robots.txt is untrusted, and a pattern like /a*a*a*a*...$ makes a regex backtrack for minutes."""
        anchored = pattern.endswith("$")
        if anchored:
            pattern = pattern[:-1]
        return _normalize_pct(pattern).split("*"), anchored

    def can_fetch(self, url: str) -> bool:
        if self.disallow_all:
            return False
        p = urlsplit(browser_url(url))
        target = _normalize_pct(remove_dot_segments(p.path) + ("?" + p.query if p.query else ""))
        best_len, allow = -1, True
        for is_allow, length, pat in self._rules:
            if (length > best_len or (length == best_len and is_allow)) and _wild_match(pat, target):
                best_len, allow = length, is_allow
        return allow

    def crawl_delay(self) -> float | None:
        return self._delay


class Robots:
    """robots.txt per origin, fetched through the run's browser context. A missing robots.txt (4xx) or
    one that can't be fetched means everything is allowed. A server error (5xx) means nothing is, as
    RFC 9309 asks; `on_note` is told so once per site."""

    def __init__(
        self, context: BrowserContext, timeout_s: float, on_note: Callable[[str], None] | None = None,
        guard: Callable[[str], bool] | None = None,
    ):
        self._context = context
        self._guard = guard  # signed in: redirects are followed by guarded_get, never to a refused address
        self._timeout_ms = timeout_s * 1000
        self._on_note = on_note
        self._parsers: dict[str, RobotsRules | None] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def _parser(self, url: str) -> RobotsRules | None:
        origin = url_origin(url)
        if origin in self._parsers:
            return self._parsers[origin]
        # The crawl and the picture downloads (redirects) ask at the same time: one fetch, one note per site.
        async with self._locks.setdefault(origin, asyncio.Lock()):
            return await self._load(origin)

    async def _load(self, origin: str) -> RobotsRules | None:
        if origin not in self._parsers:
            parser: RobotsRules | None = None
            try:
                if self._guard is not None:
                    resp = await guarded_get(
                        self._context.request, f"{origin}/robots.txt", self._guard, timeout=self._timeout_ms
                    )
                else:
                    resp = await self._context.request.get(f"{origin}/robots.txt", timeout=self._timeout_ms)
                try:
                    if resp.ok:
                        # Not resp.text(): it decodes strictly, and one Latin-1 comment ("# Café") would
                        # raise and end the whole run.
                        # Only the first 500 KiB is read, as RFC 9309 allows (and Google does).
                        body = await resp.body()
                        if len(body) > ROBOTS_MAX_BYTES:  # and not the cut-off half of a rule
                            end = body.rfind(b"\n", 0, ROBOTS_MAX_BYTES)
                            body = body[: end + 1 if end >= 0 else ROBOTS_MAX_BYTES]
                        text = body.decode("utf-8", "replace")
                        parser = RobotsRules(text)
                    elif resp.status >= 500:
                        parser = RobotsRules(disallow_all=True)
                        if self._on_note:
                            self._on_note(
                                f"robots.txt on {origin} answered HTTP {resp.status}, so the site counts as closed "
                                "to crawlers; turn off Respect robots.txt to crawl it anyway"
                            )
                finally:
                    try:
                        await resp.dispose()
                    except PlaywrightError:  # pragma: no cover - the context is already closing
                        pass
            except PlaywrightError as e:
                log.info("robots.txt unavailable for %s: %s", origin, str(e).splitlines()[0])
            except Exception as e:  # noqa: BLE001 - an unreadable robots.txt is a missing one, never a failed run
                log.info("robots.txt unreadable for %s: %s: %s", origin, type(e).__name__, e)
                parser = None
            self._parsers[origin] = parser
        return self._parsers[origin]

    async def ask_ahead(self, urls: Iterable[str]) -> None:
        """Reads the robots.txt of every site in `urls` not read yet, several at once: allowed() then answers at once,
        instead of a page's picture hosts being asked one after another."""
        ask: dict[str, str] = {}
        for u in urls:
            try:
                ask.setdefault(url_origin(u), u)
            except ValueError:
                pass  # an address nobody can read: allowed() deals with it
        few = asyncio.Semaphore(ROBOTS_AT_ONCE)

        async def one(url: str) -> None:
            async with few:
                await self._parser(url)

        await asyncio.gather(*(one(u) for origin, u in ask.items() if origin not in self._parsers))

    async def allowed(self, url: str) -> bool:
        parser = await self._parser(url)
        return parser is None or parser.can_fetch(url)

    async def crawl_delay(self, url: str) -> float:
        parser = await self._parser(url)
        delay = parser.crawl_delay() if parser else None
        return float(delay) if delay else 0.0
