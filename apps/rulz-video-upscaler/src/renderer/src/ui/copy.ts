/** Copies the text of an element. The app gives its window no permissions, also not for the clipboard, so mostly the text is
 *  marked and copied as Ctrl+C would do it. */
export async function copyText(el: HTMLElement): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(el.textContent ?? '')
    return true
  } catch {
    const range = document.createRange()
    range.selectNodeContents(el)
    const marked = window.getSelection()
    marked?.removeAllRanges()
    marked?.addRange(range)
    return document.execCommand('copy')
  }
}
