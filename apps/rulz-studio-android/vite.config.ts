/// <reference types="vitest/config" />
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// ws: and wss: let the app reach RulZ Studio on the computer; nothing else leaves the phone.
const PROD_CSP = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:",
  "font-src 'self' data:",
  "media-src 'self' blob:",
  "connect-src 'self' ws: wss:"
].join('; ')

function productionCsp(): Plugin {
  return {
    name: 'rulz-production-csp',
    apply: 'build',
    transformIndexHtml(html) {
      return html.replace('<head>', `<head>\n    <meta http-equiv="Content-Security-Policy" content="${PROD_CSP}" />`)
    }
  }
}

const { version } = JSON.parse(readFileSync(resolve(__dirname, 'package.json'), 'utf8')) as { version: string }

// tests/forms.test.ts checks the phone's requests with Studio's own validator, which imports shared modules the phone has no
// copy of. Only the tests may take those from the desktop app: a build that needs one fails, as it should.
const desktopShared = resolve(__dirname, '../rulz-studio/src/shared')
const desktopOnly = (existsSync(desktopShared) ? readdirSync(desktopShared) : [])
  .filter((f) => f.endsWith('.ts') && !existsSync(resolve(__dirname, 'src/shared', f)))
  .map((f) => ({ find: `@shared/${f.slice(0, -3)}`, replacement: resolve(desktopShared, f) }))

export default defineConfig({
  define: { __APP_VERSION__: JSON.stringify(version) },
  resolve: { alias: { '@shared': resolve(__dirname, 'src/shared') } },
  plugins: [react(), tailwindcss(), productionCsp()],
  build: { outDir: 'dist', emptyOutDir: true, chunkSizeWarningLimit: 2000 },
  server: { host: '127.0.0.1', port: 5199 },
  test: { include: ['tests/**/*.test.ts'], environment: 'node', alias: desktopOnly }
})
