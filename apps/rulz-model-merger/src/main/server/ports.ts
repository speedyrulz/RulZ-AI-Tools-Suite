// A port is free only when Node can bind it on 127.0.0.1 AND on 0.0.0.0 (a server that listens on all addresses, or
// only on localhost, blocks one of the two). Port 8188 belongs to the user's own ComfyUI and is never used.
import net from 'node:net'
import { USER_COMFY_PORT } from './launch'

export function canBindLocally(port: number, host = '127.0.0.1'): Promise<boolean> {
  return new Promise((resolve) => {
    const srv = net.createServer()
    srv.once('error', () => resolve(false))
    srv.listen({ port, host, exclusive: true }, () => srv.close(() => resolve(true)))
  })
}

export type BindCheck = (port: number, host: string) => Promise<boolean>

export async function isPortFree(port: number, canBind: BindCheck = canBindLocally): Promise<boolean> {
  if (!Number.isInteger(port) || port < 1 || port > 65535 || port === USER_COMFY_PORT) return false
  if (!(await canBind(port, '127.0.0.1'))) return false
  return canBind(port, '0.0.0.0')
}

export interface PortScan {
  port: number | null
  /** 'none-free': every port in the span is taken. */
  reason: 'none-free' | null
  /** Ports seen in use during the scan (worth probing for other ComfyUI servers). */
  listening: Set<number>
}

/** `reserved`: ports of the app's other server, which may not be bound yet (it is still starting). They are skipped. */
export async function scanForFreePort(start: number, span = 50, canBind: BindCheck = canBindLocally, reserved: readonly number[] = []): Promise<PortScan> {
  const listening = new Set<number>()
  for (let p = Math.max(1, start); p < start + span && p <= 65535; p++) {
    if (p === USER_COMFY_PORT || reserved.includes(p)) continue
    if (await isPortFree(p, canBind)) return { port: p, reason: null, listening }
    listening.add(p)
  }
  return { port: null, reason: 'none-free', listening }
}

export async function findFreePort(start: number, span = 50, canBind?: BindCheck): Promise<number | null> {
  return (await scanForFreePort(start, span, canBind)).port
}
