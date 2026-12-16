// The window's rental calls, as ipcMain handlers on 'studio:rental.<name>'. They are registered for the window only: they
// are not part of the handlers that phone access can reach, and none of them is in PHONE_INVOKE. The manager checks the
// limits, the filter and the choices itself; here only the shapes it does not look at are checked.
import type { MarkMachineRequest, RentalApi } from '@shared/rental'
import type { Handler } from '../ipc'

const machineId = (v: unknown): number => {
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v <= 0) throw new Error('That machine is not known.')
  return v
}
const short = (v: unknown, max: number): string => (typeof v === 'string' ? v.slice(0, max) : '')
const numberOrNull = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null)

function markRequest(v: unknown): MarkMachineRequest {
  const o = (typeof v === 'object' && v !== null ? v : {}) as Record<string, unknown>
  const host = numberOrNull(o.hostId)
  return {
    machineId: machineId(o.machineId),
    note: short(o.note, 200),
    gpu: short(o.gpu, 100),
    hostId: host !== null && Number.isSafeInteger(host) ? host : null,
    dph: numberOrNull(o.dph)
  }
}

export function createRentalHandlers(svc: RentalApi): Record<string, Handler> {
  return {
    'rental.state': () => svc.state(),
    'rental.setVastKey': (key) => svc.setVastKey(short(key, 1000)),
    'rental.setHfToken': (token) => svc.setHfToken(short(token, 1000)),
    'rental.addSshKey': () => svc.addSshKey(),
    'rental.choices': () => svc.choices(),
    'rental.searchOffers': (filter, choices) => svc.searchOffers(filter as never, choices as never),
    'rental.estimate': (offer, choices, limits) => svc.estimate(offer as never, choices as never, limits as never),
    'rental.rent': (req) => svc.rent(req as never),
    'rental.checkRent': () => svc.checkRent(),
    'rental.dismissRent': () => svc.dismissRent(),
    'rental.addChoices': (choices) => svc.addChoices(choices as never),
    'rental.retrySetup': () => svc.retrySetup(),
    'rental.forgetHostKey': () => svc.forgetHostKey(),
    'rental.start': (limits) => svc.start(limits as never),
    // Only a plain `true` goes past the questions about open jobs and missing results.
    'rental.stop': (force) => svc.stop(force === true),
    'rental.destroy': (label, force) => svc.destroy(short(label, 100), force === true),
    'rental.keepOneHour': () => svc.keepOneHour(),
    'rental.setLimits': (limits) => svc.setLimits(limits as never),
    'rental.log': () => svc.log(),
    'rental.machines': () => svc.machines(),
    'rental.ignoreMachine': (req) => svc.ignoreMachine(markRequest(req)),
    'rental.unignoreMachine': (id) => svc.unignoreMachine(machineId(id)),
    'rental.favoriteMachine': (req) => svc.favoriteMachine(markRequest(req)),
    'rental.unfavoriteMachine': (id) => svc.unfavoriteMachine(machineId(id))
  }
}
