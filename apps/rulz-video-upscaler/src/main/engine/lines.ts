// Cuts a stream into lines, also when a line or a letter comes in several chunks.
import { StringDecoder } from 'node:string_decoder'

const MAX_LINE = 64 * 1024 * 1024

export class Lines {
  private rest = ''
  private readonly decoder = new StringDecoder('utf8')

  /** `progress`: text after a carriage return replaces what stands before it, as in a console. */
  constructor(
    private readonly take: (line: string) => void,
    private readonly progress = false
  ) {}

  push(chunk: Buffer): void {
    const parts = (this.rest + this.decoder.write(chunk)).split('\n')
    this.rest = parts.pop() ?? ''
    for (const part of parts) this.give(part)
    if (this.progress && this.rest.includes('\r')) this.rest = lastOf(this.rest) + (this.rest.endsWith('\r') ? '\r' : '')
    if (this.rest.length > MAX_LINE) this.rest = ''
  }

  /** What came after the last line break, when the stream ends. */
  end(): void {
    const last = this.rest + this.decoder.end()
    this.rest = ''
    this.give(last)
  }

  private give(text: string): void {
    const line = this.progress ? lastOf(text) : text.replace(/\r$/, '')
    if (line.trim() !== '') this.take(line)
  }
}

/** The text a console would show last in this line. */
function lastOf(text: string): string {
  return text.split('\r').findLast((part) => part.trim() !== '') ?? ''
}
