// "Undo" in the dialog of "Undo last task", for the end-to-end tests that go on working afterwards.
import type { Page } from 'playwright-core'

/**
 * Presses it and waits until the app says that the undo is done. The conversation shows it a moment earlier: the app
 * still saves then, and until that is done it refuses a new request ("Wait for the undo to finish first.").
 */
export async function pressUndo(page: Page): Promise<void> {
  // The message of an earlier undo can still be there.
  await page.evaluate("document.querySelectorAll('[data-sonner-toast]').forEach((t) => t.setAttribute('data-seen', ''))")
  await page.getByRole('dialog').getByRole('button', { name: 'Undo', exact: true }).click()
  await page.locator('[data-sonner-toast]:not([data-seen])').filter({ hasText: 'Undone. Your project is back to how it was.' }).waitFor()
}
