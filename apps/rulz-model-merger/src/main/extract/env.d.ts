// Vite: `import text from './file.py?raw'` bundles the file's text.
declare module '*?raw' {
  const text: string
  export default text
}
