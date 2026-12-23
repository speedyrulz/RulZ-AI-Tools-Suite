// Word text: the tab stops a paragraph defines are formatting, not tabs in its text.
import { strToU8, zipSync } from 'fflate'
import { expect, it } from 'vitest'
import { readOffice } from '../src/main/pdf/office'

it('does not write a tab for each tab stop a Word paragraph defines', () => {
  const xml =
    '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' +
    '<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/><w:tab w:val="right" w:pos="9000"/></w:tabs></w:pPr><w:r><w:t>First</w:t></w:r></w:p>' +
    '<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr><w:r><w:t>a</w:t><w:tab/><w:t>b</w:t></w:r></w:p>' +
    '</w:body></w:document>'
  const file = zipSync({ '[Content_Types].xml': strToU8('<Types/>'), 'word/document.xml': strToU8(xml) })
  expect(readOffice(file).text).toBe('First\na\tb')
})
