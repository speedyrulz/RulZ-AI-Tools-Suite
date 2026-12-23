// Git pull, with the real git.exe on repos in a temporary folder. No network: the "server" is a folder.
import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { Git, gitEnv, reasonFrom } from '../../src/main/git'
import { runProgram, type RunProgram } from '../../src/main/systemPrograms'
import { World } from './helpers'

const settings = { GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: 'NUL', GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@example.com', GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@example.com' }
const env = { ...gitEnv(process.env), ...settings }
const sh = (cwd: string, ...args: string[]): string => execFileSync('git', args, { cwd, env: env as NodeJS.ProcessEnv, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim()

function repos(w = new World()) {
  const server = join(w.root, 'server.git')
  const other = join(w.root, 'other')
  const mine = join(w.c, 'mine ü')
  sh(w.root, 'init', '--bare', '-b', 'main', server)
  sh(w.root, 'clone', server, other)
  const push = (name: string, text = name): void => {
    w.write(join(other, name), text)
    sh(other, 'add', name)
    sh(other, 'commit', '-m', name)
    sh(other, 'push', 'origin', 'HEAD:main')
  }
  push('sub/a.txt')
  sh(w.root, 'clone', server, mine)
  const held: string[] = []
  const git = new Git({ fs: w.real, run: runProgram, env, releaseFolder: (f) => (held.push(f), () => held.push('back')) })
  return { w, mine, push, git, held }
}

describe('Git pull', () => {
  it('brings in new commits, also from a folder inside the repo, and says when there are none', async () => {
    const { mine, push, git, held } = repos()
    expect(await git.root(join(mine, 'sub'))).toBe(mine)
    push('b.txt')
    push('c.txt')
    expect(await git.pull(join(mine, 'sub'))).toEqual({ name: 'mine ü', commits: 2 })
    expect(fs.existsSync(join(mine, 'c.txt'))).toBe(true)
    expect(held).toEqual([mine, 'back'])
    expect(await git.pull(mine)).toEqual({ name: 'mine ü', commits: 0 })
  }, 60_000)

  it('never merges: with changes on both sides it stops and leaves everything as it was', async () => {
    const { w, mine, push, git } = repos()
    push('b.txt')
    w.write(join(mine, 'own.txt'))
    sh(mine, 'add', 'own.txt')
    sh(mine, 'commit', '-m', 'own')
    sh(mine, 'config', 'pull.rebase', 'true')
    const head = sh(mine, 'rev-parse', 'HEAD')
    await expect(git.pull(mine)).rejects.toThrow(/both changed/)
    expect(sh(mine, 'rev-parse', 'HEAD')).toBe(head)
    expect(sh(mine, 'status', '--porcelain')).toBe('')
  }, 60_000)

  it('does not overwrite a changed file', async () => {
    const { w, mine, push, git } = repos()
    push('sub/a.txt', 'theirs')
    w.write(join(mine, 'sub', 'a.txt'), 'my work')
    await expect(git.pull(mine)).rejects.toThrow(/would be overwritten/)
    expect(w.read(join(mine, 'sub', 'a.txt'))).toBe('my work')
  }, 60_000)

  it('says when there is no server, no repo or no Git, and runs once at a time', async () => {
    const w = new World()
    sh(w.c, 'init', '-b', 'main')
    const release = () => () => undefined
    const git = new Git({ fs: w.real, run: runProgram, env, releaseFolder: release })
    await expect(git.pull(w.c)).rejects.toThrow(/not linked/)
    expect(await git.root(w.d)).toBeNull()
    await expect(git.pull(w.d)).rejects.toThrow(/not in a Git repo/)
    await expect(new Git({ fs: w.real, run: runProgram, env: { Path: '.;' }, releaseFolder: release }).pull(w.c)).rejects.toThrow(/not installed/)
    let go = (): void => undefined
    const slow: RunProgram = () => new Promise((r) => (go = () => r({ code: 0, stdout: Buffer.alloc(0), timedOut: false })))
    const two = new Git({ fs: w.real, run: slow, env, releaseFolder: release })
    void two.pull(w.c).catch(() => undefined)
    await expect.poll(() => two.pull(w.c).then(() => '', (e: Error) => e.message)).toMatch(/already running/)
    go()
  }, 60_000)

  it('starts git.exe by its full path, never one that lies in the repo', async () => {
    const w = new World()
    fs.mkdirSync(join(w.c, '.git'))
    w.write(join(w.c, 'git.exe'))
    const real = w.write(join(w.d, 'git.exe'))
    const files = new Set<string>()
    const run: RunProgram = async (file) => (files.add(file), { code: 0, stdout: Buffer.alloc(0), timedOut: false })
    await new Git({ fs: w.real, run, env: { PATH: `.;;relative;${w.c};"${w.d}"` }, releaseFolder: () => () => undefined }).pull(w.c)
    expect([...files]).toEqual([real])
  })

  it('stops Git and what it started at the time limit, and only then is it done', async () => {
    const { w, mine, push } = repos()
    push('b.txt')
    const mark = join(w.root, 'late').replaceAll('\\', '/')
    // the "server side" of the pull runs as a child of Git
    sh(mine, 'config', 'remote.origin.uploadpack', `sleep 4; touch '${mark}'; git-upload-pack`)
    const git = new Git({ fs: w.real, run: runProgram, env, pullMs: 1000, releaseFolder: () => () => undefined })
    const pull = git.pull(mine)
    const failed = expect(pull).rejects.toThrow(/was stopped/)
    await expect.poll(() => git.running).toBe(true)
    await git.idle()
    expect(git.running).toBe(false)
    await failed
    await new Promise((r) => setTimeout(r, 4500))
    expect(fs.existsSync(mark)).toBe(false)
  }, 60_000)

  it('makes SSH fail rather than ask, unless the person set their own SSH command', async () => {
    const w = new World()
    fs.mkdirSync(join(w.c, '.git'))
    w.write(join(w.d, 'git.exe'))
    const used = async (own: string, more = {}): Promise<string | undefined> => {
      let ssh: string | undefined
      const run: RunProgram = async (_f, args, o) => {
        if (args[0] === 'pull') ssh = o.env?.GIT_SSH_COMMAND
        return { code: 0, stdout: Buffer.from(args[0] === 'config' ? own : ''), timedOut: false }
      }
      await new Git({ fs: w.real, run, env: { PATH: w.d, ...more }, releaseFolder: () => () => undefined }).pull(w.c)
      return ssh
    }
    expect(await used('')).toBe('ssh -oBatchMode=yes')
    expect(await used('plink')).toBeUndefined()
    expect(await used('', { GIT_SSH_COMMAND: 'mine' })).toBe('mine')
  })

  it('hides a sign-in in an address and leaves out the hints', () => {
    const text = reasonFrom("hint: x\nfatal: unable to access 'https://me:secret@example.com/r.git/': Could not resolve host\n")
    expect(text).toMatch(/^The server could not be reached\.\n/)
    expect(text).not.toMatch(/secret|hint/)
  })

  it('does not take over a repo set in the environment, and never waits for typing', () => {
    expect(gitEnv({ GIT_DIR: 'x', git_work_tree: 'y', LANGUAGE: 'de', PATH: 'p' })).toEqual({ PATH: 'p', GIT_TERMINAL_PROMPT: '0', LC_ALL: 'C.UTF-8' })
  })
})
