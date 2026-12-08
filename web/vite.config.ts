import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Served by the Trainer's Python server under /app/. File names carry no content hash (the contract), so a change
// touches the small files only and the browser revalidates by ETag.
export default defineConfig({
  base: '/app/',
  plugins: [react(), tailwindcss()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    cssCodeSplit: false,
    sourcemap: false,
    rollupOptions: {
      output: {
        entryFileNames: 'assets/index.js',
        chunkFileNames: 'assets/[name].js',
        assetFileNames: (info) => (info.names?.[0]?.endsWith('.css') ? 'assets/index.css' : 'assets/[name][extname]'),
        manualChunks(id) {
          // ECharts and its renderer load only when the first chart is drawn: assets/charts.js
          if (id.includes('node_modules/echarts') || id.includes('node_modules/zrender') || id.endsWith('/src/charts.ts')) return 'charts'
          if (id.includes('node_modules')) return 'vendor'
          return undefined
        }
      }
    }
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts', 'src/**/*.test.tsx']
  }
})
