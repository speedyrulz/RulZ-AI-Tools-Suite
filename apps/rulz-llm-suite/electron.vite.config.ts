import { resolve } from 'node:path'
import { defineConfig } from 'electron-vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import type { Plugin } from 'vite'

// The dev server needs inline scripts for React Fast Refresh, so the strict CSP is only
// injected into production builds.
const PROD_CSP = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:",
  "media-src 'self' blob:", // Read aloud plays its sound from a blob
  "font-src 'self' data:",
  "connect-src 'self'"
].join('; ')

function productionCsp(): Plugin {
  return {
    name: 'rulz-production-csp',
    apply: 'build',
    transformIndexHtml(html) {
      return html.replace(
        '<head>',
        `<head>\n    <meta http-equiv="Content-Security-Policy" content="${PROD_CSP}" />`
      )
    }
  }
}

const shared = { '@shared': resolve(__dirname, 'src/shared') }

export default defineConfig({
  main: {
    resolve: { alias: shared },
    build: {
      // Bundled rather than read from node_modules: every start loaded them from some 370 small files.
      // Not ws: in a bundle its optional native helper becomes an empty object, and the first message then ends the app.
      externalizeDeps: { exclude: ['@modelcontextprotocol/sdk', 'qrcode', 'zod'] },
      rollupOptions: {
        // The PDF and grep worker threads are main-process files of their own (out/main/pdfWorker.js, grepWorker.js), so they also work from inside app.asar.
        input: {
          // Started first (package.json "main"); it loads index.js.
          boot: resolve(__dirname, 'src/main/boot.ts'),
          index: resolve(__dirname, 'src/main/index.ts'),
          pdfWorker: resolve(__dirname, 'src/main/pdf/worker.ts'),
          grepWorker: resolve(__dirname, 'src/main/files/grepWorker.ts')
        }
      }
    }
  },
  preload: {
    resolve: { alias: shared }
  },
  renderer: {
    resolve: {
      alias: {
        ...shared,
        '@renderer': resolve(__dirname, 'src/renderer/src')
      }
    },
    plugins: [react(), tailwindcss(), productionCsp()],
    // The Mermaid worker (lib/mermaid.worker.ts) loads each kind of diagram when it is needed: that takes module chunks.
    worker: { format: 'es' }
  }
})
