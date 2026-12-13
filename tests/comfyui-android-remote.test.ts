import { existsSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { findApp } from '@shared/catalog'
import { COMFY_REMOTE_TAG_PREFIX, PHONE_APP_SOURCES } from '../src/main/phoneApp'
import { SUITE_REPO } from '../src/shared/catalog'

const ROOT = join(__dirname, '..')
const DIR = 'apps/rulz-comfyui-android-remote'
// Line endings normalized: a Windows checkout has CRLF (text=auto).
const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8').replace(/\r\n/g, '\n')

describe('RulZ ComfyUI Android Remote', () => {
  it("is a phone app: its QR code is on RulZ ComfyUI Launcher's page", () => {
    expect(findApp('comfyui-android-remote')).toBeUndefined()
    expect(findApp('comfyui-launcher')!.phoneApp).toBe('comfyui-android-remote')
    expect(PHONE_APP_SOURCES['comfyui-android-remote']).toEqual([[SUITE_REPO, 'comfyui-android-remote-v']])
    expect(COMFY_REMOTE_TAG_PREFIX).toBe('comfyui-android-remote-v')
    expect(read('src/renderer/src/pages/HomePage.tsx')).toContain('<PhoneAppButton appId="comfyui-android-remote" />')
  })

  it('is built as a native Gradle app by the release workflow, signed with the debug key', () => {
    const workflow = read('.github/workflows/apps.yml')
    expect(workflow).toContain("'comfyui-android-remote-v*'")
    expect(workflow).toContain('[comfyui-android-remote]=rulz-comfyui-android-remote')
    expect(workflow).toMatch(/'comfyui-android-remote' = @\{ dir = 'rulz-comfyui-android-remote'; [^}]*kind = 'gradle-android' \}/)
    expect(workflow).toContain("env.KIND == 'android' || env.KIND == 'gradle-android'\n        name: Put the signing key in place")
    expect(workflow).toContain('RulZ-ComfyUI-Remote-$env:VERSION.apk')
  })

  it('has one version, which ship.json reads, and a versionCode', () => {
    const gradle = read(`${DIR}/app/build.gradle.kts`)
    expect(gradle).toMatch(/versionName = "\d+\.\d+\.\d+"/)
    expect(Number(gradle.match(/versionCode = (\d+)/)?.[1])).toBeGreaterThanOrEqual(2)
    const ship = JSON.parse(read('.claude/ship.json')) as { components: { id: string }[] }
    expect(ship.components.some((c) => c.id === 'comfyui-android-remote')).toBe(true)
  })

  it('carries the RulZ launcher icon, a license and a logo notice', () => {
    for (const f of ['LICENSE', 'LOGO-NOTICE.md', 'README.md', 'gradlew', 'gradlew.bat'])
      expect(existsSync(join(ROOT, DIR, f)), f).toBe(true)
    for (const d of ['mdpi', 'hdpi', 'xhdpi', 'xxhdpi', 'xxxhdpi'])
      for (const f of ['ic_launcher.png', 'ic_launcher_round.png', 'ic_launcher_foreground.png'])
        expect(existsSync(join(ROOT, DIR, 'app/src/main/res', `mipmap-${d}`, f)), `${d}/${f}`).toBe(true)
    const manifest = read(`${DIR}/app/src/main/AndroidManifest.xml`)
    expect(manifest).toContain('android:icon="@mipmap/ic_launcher"')
    expect(manifest).toContain('android:roundIcon="@mipmap/ic_launcher_round"')
    expect(read('tools/make_app_icons.py')).toContain('"comfyui-android-remote"')
    if (process.platform !== 'win32') expect(statSync(join(ROOT, DIR, 'gradlew')).mode & 0o111).not.toBe(0)
  })

  it('is listed in the suite README with its tag prefix', () => {
    expect(read('README.md')).toContain('[RulZ ComfyUI Android Remote](apps/rulz-comfyui-android-remote)')
    expect(read('README.md')).toContain('`comfyui-android-remote-v`')
    expect(read(`${DIR}/README.md`)).toContain('/wiki/ComfyUI-Android-Remote')
  })
})
