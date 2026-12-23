// What the OpenRouter and vast.ai stores share: which calls are in flight, and which of two copies of main's state is newer.
// Each store gives the busy checks its own channel names, so a mistyped channel stays a compile error.

export interface Inflight {
  /** Keys of the calls in flight (see callKey). */
  inflight: Record<string, true>
}

export const callKey = (channel: string, args: unknown[]): string => `${channel}:${JSON.stringify(args)}`

/** An event can overtake the reply to an action; the older of the two must not win. */
export const newer = <T extends { rev: number }>(have: T | null, got: T): { state: T } => ({ state: have && have.rev > got.rev ? have : got })

/** Is this exact call in flight (for disabling its button)? */
export const callBusy = (s: Inflight, channel: string, ...args: unknown[]): boolean => !!s.inflight[callKey(channel, args)]

/** Any call of a channel in flight, whatever its arguments. */
export const channelBusy = (s: Inflight, channel: string): boolean => Object.keys(s.inflight).some((k) => k.startsWith(`${channel}:`))
