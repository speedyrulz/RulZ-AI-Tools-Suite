// "Is this OK?": which answers the phone offers.
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { ApprovalButtons } from '../src/components/ApprovalSheet'

const labels = (once?: boolean): string[] =>
  [...renderToStaticMarkup(createElement(ApprovalButtons, { once, armed: true, decide: () => undefined })).matchAll(/<button[^>]*>([^<]*)<\/button>/g)].map((m) => m[1])

describe('the answers to "Is this OK?"', () => {
  it('offers "Allow for this task" on an ordinary question, also from a computer older than 0.31.2', () => {
    expect(labels()).toEqual(['Don’t allow', 'Allow for this task', 'Allow'])
  })

  it('leaves it out of a question that is asked every time', () => {
    expect(labels(true)).toEqual(['Don’t allow', 'Allow'])
  })
})
