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
      // Bundled: read from node_modules inside app.asar, their many small files slow down every start. They stay in
      // package.json's dependencies (the MCP library needs zod). Never add ws: Vite replaces its optional bufferutil with
      // an empty object, and the first message from a phone would then crash the app.
      externalizeDeps: { exclude: ['zod', 'qrcode'] },
      rollupOptions: {
        // boot.ts is started (package.json main) and loads the app, out/main/agent.js. It is built as index.js, the name the
        // app itself had: run.bat starts what is there, and a build from before boot.ts must still start.
        // The PDF worker thread is a main-process file of its own (out/main/pdfWorker.js), so it also works from inside app.asar.
        input: { index: resolve(__dirname, 'src/main/boot.ts'), agent: resolve(__dirname, 'src/main/index.ts'), pdfWorker: resolve(__dirname, 'src/main/pdf/worker.ts') }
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
    // Half the script to read and parse at each start (electron-vite leaves it off).
    build: { minify: 'esbuild' }
  }
})
