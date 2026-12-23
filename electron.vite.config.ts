import { resolve } from 'node:path'
import { defineConfig } from 'electron-vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import type { Plugin } from 'vite'

// The dev server needs inline scripts for React Fast Refresh, so the strict CSP is only
// injected into production builds. README images may come from GitHub, so https: images are allowed.
const PROD_CSP = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob: rulz: https:",
  "font-src 'self' data:",
  "connect-src 'self' rulz:"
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
      rollupOptions: {
        // The workflow runner is a program of its own beside the launcher (docs/workflow-runner.md).
        // boot.ts is started (package.json main) and loads the launcher, out/main/launcher.js.
        input: { index: resolve(__dirname, 'src/main/boot.ts'), launcher: resolve(__dirname, 'src/main/index.ts'), runner: resolve(__dirname, 'src/runner/main.ts') }
      }
    }
  },
  preload: {
    resolve: { alias: shared },
    build: {
      rollupOptions: {
        // The Workflows window has a preload of its own, which gives it window.flow and nothing else.
        input: { index: resolve(__dirname, 'src/preload/index.ts'), flow: resolve(__dirname, 'src/preload/flow.ts') }
      }
    }
  },
  renderer: {
    resolve: {
      alias: {
        ...shared,
        '@renderer': resolve(__dirname, 'src/renderer/src'),
        // The README parser runs in a worker (lib/readme.worker.ts). This package's "browser" build needs `document`,
        // which a worker does not have, so use its plain build (it works anywhere).
        'decode-named-character-reference': resolve(__dirname, 'node_modules/decode-named-character-reference/index.js')
      }
    },
    plugins: [react(), tailwindcss(), productionCsp()],
    worker: { format: 'es' },
    build: {
      // Half the script to read and parse at each start (electron-vite leaves it off).
      minify: 'esbuild',
      rollupOptions: {
        // flow.html is the Workflows window: the guide's new look, with its own stylesheet and no Tailwind.
        input: { index: resolve(__dirname, 'src/renderer/index.html'), flow: resolve(__dirname, 'src/renderer/flow.html') }
      }
    }
  }
})
