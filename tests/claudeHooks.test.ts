import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'

// The hooks in .claude/hooks, run as Claude Code runs them: the event on stdin, the decision on stdout.

const root = resolve(__dirname, '..')
const elsewhere = mkdtempSync(join(tmpdir(), 'hooks-'))
const repo = join(elsewhere, 'suite') // a stand-in for this repository, so the test does not depend on how it was fetched
for (const d of ['.git', '.claude', 'wiki', 'apps/x']) mkdirSync(join(repo, d), { recursive: true })
writeFileSync(join(repo, '.claude/ship.json'), '{}')
mkdirSync(join(elsewhere, 'other', '.git'), { recursive: true })
afterAll(() => rmSync(elsewhere, { recursive: true, force: true }))

function decision(hook: string, command: string, cwd = repo, tool = 'Bash'): string {
  const done = spawnSync(process.execPath, [join(root, '.claude/hooks', hook), '--hook'], {
    input: JSON.stringify({ tool_name: tool, tool_input: { command }, cwd }), encoding: 'utf8'
  })
  expect(done.stderr).toBe('')
  expect(done.status).toBe(0)
  return done.stdout ? JSON.parse(done.stdout).hookSpecificOutput.permissionDecision : 'none'
}

describe('gpu-approval', () => {
  const gpu = (command: string, tool?: string): string => decision('gpu-approval.mjs', command, repo, tool)

  it.each([
    'vastai create instance 123 --image x',
    'vastai --api-key k start instance 5',
    'cd apps && timeout 60 vastai launch instance -g RTX_4090',
    'bash -c "vastai create instance 1"',
    'id=$(vastai create instance 1 --raw)',
    "curl -X PUT https://console.vast.ai/api/v0/asks/42/ -d '{}'",
    "python3 - <<'PY'\nimport requests\nrequests.put('https://console.vast.ai/api/v0/asks/42/')\nPY",
    'python -m mqo run job.json',
    'PYTHONPATH=. nohup python3.12 -m mqo measure job.json > log 2>&1 &',
    '"C:/venv/Scripts/python.exe" -m rulztrainer.train config.yaml',
    '"$PY" -m rulzmusic.train c.yaml',
    'uv run python rulzllm/train.py c.yaml',
    'python scripts/vast/rulz_remote.py --instance 3 start --job a --from b',
    'python scripts/vast/rulz_fleet.py queue add --job a',
    'python scripts/vast/rulz_remote.py ssh -- python -m rulztrainer.train c.yaml',
    'ssh -p 22 root@host "cd /workspace && python -m mqo run job.json"',
    'accelerate launch train.py',
    'python -I -u -X utf8 apps/rulz-video-upscaler/engine/service.py --work w --wangp WanGP --config c --models m --loras l',
    'cd apps/rulz-video-upscaler/engine && python service.py --work=w --wangp=WanGP < render.txt',
    'python scripts/salad_trial.py app --gpu "RTX 3090 (24 GB)" --spend',
    'echo yes | python apps/RulzTrainer/scripts/salad_trial.py run --gpu 3090 --sp',
    'cd apps/RulzTrainer && python -m scripts.salad_trial run --gpu 3090 --spend',
    "curl -X POST https://api.salad.com/api/public/organizations/o/projects/p/containers/g/start -H 'Salad-Api-Key: k'",
    `curl https://api.salad.com/api/public/organizations/o/projects/p/containers -d '{"autostart_policy": true}'`,
    `curl -X PATCH https://api.salad.com/api/public/organizations/o/projects/p/containers/g --json '{"replicas": 1}'`,
    "python -c \"import requests; b='https://api.salad.com/api/public/organizations/o/projects/p/containers/g'; requests.post(b+'/stop'); requests.post(b+'/start')\"",
    "python -c \"import requests; requests.post('https://api.salad.com/api/public/organizations/o/projects/p/containers/g/start')\"",
    "curl -s http://127.0.0.1:8188/prompt -d @w.json"
  ])('asks before: %s', (command) => expect(gpu(command)).toBe('ask'))

  it.each([
    'vastai show instances',
    'vastai search offers "gpu_name=RTX_4090"',
    'vastai destroy instance 5',
    'vastai create instance --help',
    'grep -rn "vastai create instance" apps',
    'git commit -m "vastai create instance; python -m mqo run now asks"',
    "cat > notes.md <<'EOF'\npython -m mqo run job.json\nEOF",
    'echo ok # vastai create instance 1',
    'python -m mqo run job.json --dry-run',
    'python scripts/salad_trial.py app --gpu "RTX 3090 (24 GB)"',
    'python scripts/salad_trial.py stop',
    'curl https://api.salad.com/api/public/organizations/o/projects/p/containers/g',
    'curl -X POST https://api.salad.com/api/public/organizations/o/projects/p/containers/g/stop',
    'python -m mqo inspect model.safetensors',
    'python apps/rulz-video-upscaler/engine/service.py --work w',
    'python -m pytest -q apps/rulz-video-upscaler/engine/tests',
    'python -m pytest tests/test_vast.py',
    'python scripts/vast/rulz_remote.py status',
    'python scripts/vast/rulz_fleet.py queue',
    'npm test'
  ])('stays silent for: %s', (command) => expect(gpu(command)).toBe('none'))

  it('reads PowerShell', () => {
    expect(gpu("& 'C:\\venv\\Scripts\\python.exe' -m mqo run job.json", 'PowerShell')).toBe('ask')
    expect(gpu('Start-Process python -ArgumentList "-m","mqo","run","job.json"', 'PowerShell')).toBe('ask')
    expect(gpu("& 'D:\\RulZ\\python.exe' -u C:\\app\\engine\\service.py --work w --wangp D:\\RulZ\\WanGP", 'PowerShell')).toBe('ask')
    expect(gpu('Get-Content C:\\ai\\job.json; python -m mqo inspect C:\\ai\\m.safetensors', 'PowerShell')).toBe('none')
  })
})

describe('no-sweeping-add', () => {
  const add = (command: string, cwd?: string): string => decision('no-sweeping-add.mjs', command, cwd)

  it.each(['git add -A', 'git add .', 'git add --all && git commit -m x', 'git add -u', 'git add :/', 'git add wiki/', 'git add wiki/*',
    'git commit -am "x"', 'git commit --all -m x', 'cd apps/x && git add -A', `git -C "${repo.replace(/\\/g, '/')}" add -A`
  ])('refuses: %s', (command) => expect(add(command)).toBe('deny'))

  it.each(['git add apps/x wiki/Home.md', 'git add -A apps/x', 'cd apps/x && git add .', 'git commit -m "no git add -A here"',
    'git commit -m "-a"', 'git commit --amend --no-edit', 'git add -n .', 'git status', 'cd ../other && git add -A'
  ])('allows: %s', (command) => expect(add(command)).toBe('none'))
})

it('settings.json starts both hooks for Bash and PowerShell', () => {
  const [entry] = JSON.parse(readFileSync(join(root, '.claude/settings.json'), 'utf8')).hooks.PreToolUse
  expect(entry.matcher).toBe('Bash|PowerShell')
  for (const h of entry.hooks) readFileSync(h.args[0].replace('${CLAUDE_PROJECT_DIR}', root))
  expect(entry.hooks).toHaveLength(2)
})
