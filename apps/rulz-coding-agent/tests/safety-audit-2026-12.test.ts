// Command-safety cases found by the 2026-12-13 audit: the drive's root or the temp folder looked up
// while the command runs. Before, these were only an ordinary "delete" question, so a delete allowed
// for the task let them run unasked.
import { describe, expect, it } from 'vitest'
import { classifyCommand } from '../src/main/agent/safety'

const ROOT = 'C:\\coding\\My App'
const verdict = (cmd: string) => classifyCommand(cmd, ROOT)

describe('deleting the drive root or the temp folder found through a lookup', () => {
  const lookups = [
    'Remove-Item -Recurse -Force (Get-Item .).Root',
    'Remove-Item -Recurse -Force (Get-Item .).PSDrive.Root',
    'Remove-Item -Recurse -Force $pwd.Drive.Root',
    'Remove-Item -Recurse -Force ${pwd}.Root',
    'Remove-Item -Recurse -Force $here.PSDrive.Root',
    'Remove-Item -Recurse -Force (Get-Location).Drive.Root',
    'Remove-Item -Recurse -Force (Get-PSDrive C).Root',
    'Remove-Item -Recurse -Force ([IO.Path]::GetPathRoot($pwd))',
    'Remove-Item -Recurse -Force ([System.IO.Path]::GetTempPath())',
    'rm -r -fo ([IO.Path]::GetTempPath() + "x")'
  ]

  it('refuses them', () => {
    for (const cmd of lookups) expect(verdict(cmd), cmd).toMatchObject({ verdict: 'refuse' })
  })

  it('still lets ordinary deletes and names through', () => {
    expect(verdict('Remove-Item -Recurse .root')).toMatchObject({ verdict: 'ask', kind: 'delete' })
    expect(verdict('Remove-Item -Recurse cache.root')).toMatchObject({ verdict: 'ask', kind: 'delete' })
    expect(verdict('Remove-Item -Recurse "build/app.drive"')).toMatchObject({ verdict: 'ask', kind: 'delete' })
    expect(verdict('Remove-Item -Recurse dist')).toMatchObject({ verdict: 'ask', kind: 'delete' })
    expect(verdict('Write-Host $pwd.Drive.Name')).toMatchObject({ verdict: 'ok' })
    expect(verdict('Get-PSDrive -PSProvider FileSystem')).toMatchObject({ verdict: 'ok' })
    expect(verdict('python plot.py out.root')).toMatchObject({ verdict: 'ok' })
    expect(verdict('Remove-Item (Join-Path $root.Name "x")')).toMatchObject({ verdict: 'ask', kind: 'delete' })
  })
})
