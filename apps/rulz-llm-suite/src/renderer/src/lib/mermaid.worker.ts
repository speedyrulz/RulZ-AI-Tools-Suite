// Draws one Mermaid diagram per message. A worker, so that a diagram that takes too long can be stopped (mermaidRender.ts).
import { draw, type DrawRequest } from './mermaidDraw'

self.onmessage = async (e: MessageEvent<DrawRequest>) => self.postMessage(await draw(e.data))
