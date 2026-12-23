import type { CapacitorConfig } from '@capacitor/cli'

const config: CapacitorConfig = {
  appId: 'com.rulz.writer.android',
  appName: 'RulZ Writer',
  webDir: 'dist',
  // The app connects to the computer with ws:// over Tailscale (which encrypts it), so the page itself is
  // served over http to keep that from counting as mixed content.
  server: { androidScheme: 'http' },
  // The published APK is a debug build, where Capacitor would by default write every call between the page and the phone
  // to the phone's log with everything in it (each kept draft, whole): slow, and no place for the owner's text.
  android: { backgroundColor: '#050505', loggingBehavior: 'none' },
  plugins: {
    SystemBars: { insetsHandling: 'css', initialViewportFitValueHint: 'cover' }
  }
}

export default config
