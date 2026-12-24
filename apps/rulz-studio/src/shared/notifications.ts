// Windows notifications about the rented card. Window only: none of these is open to the phone.

export interface NotificationSettings {
  /** A note when the rental is ready, failed to set up, starts its countdown, stopped or is gone. On by default. */
  rental: boolean
}

export interface NotificationsApi {
  get(): Promise<NotificationSettings>
  set(settings: NotificationSettings): Promise<NotificationSettings>
  /** Shows one now, whatever the switch says. `error`: why Windows did not show it, in a sentence; null when it did. */
  test(): Promise<{ error: string | null }>
}

/** The pages a notification can open. */
export type NotificationPage = 'rental'
