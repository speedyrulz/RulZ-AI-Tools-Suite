// Made-up answers of /api/v1/salad for the tests of its screens.
import type { SaladAccount, SaladGpu, SaladMachine, SaladPreview, SaladSend } from './saladModel'

export const gpu = (o: Partial<SaladGpu> = {}): SaladGpu => ({
  id: 'g3090', name: 'RTX 3090 (24 GB)', vram_gb: 24, type: 'community', high_demand: false, prices: { high: 0.25, medium: 0.2, low: 0.15, batch: 0.1 },
  limits: { cpu: [1, 16], ram_gb: [4, 60], disk_gb: [20, 250] }, fit: { level: 'ok', text: 'Fits 24 GB (the Guide\'s table).' }, ...o
})
export const big = (o: Partial<SaladGpu> = {}): SaladGpu => gpu({ id: 'g4090', name: 'RTX 4090 (24 GB)', prices: { high: 0.4, medium: 0.34, low: 0.3 }, limits: { cpu: [2, 8], ram_gb: [8, 30], disk_gb: [20, 200] }, ...o })
export const small = (o: Partial<SaladGpu> = {}): SaladGpu => gpu({ id: 'g3060', name: 'RTX 3060 (12 GB)', vram_gb: 12, prices: { high: 0.1 }, fit: { level: 'no', text: 'Does not fit 12 GB even with the most blocks swapped.' }, ...o })

export const saladPreview = (o: Partial<SaladPreview> = {}): SaladPreview => ({
  preview: 'pv1', expires_in: 600, job: 'my-lora', uploads_hash: 'h1', needs_confirm: true, datasets: [], files: [], changes: [], blockers: [], notes: [],
  datasets_upload_bytes: 1000, datasets_disk_bytes: 1000, files_bytes: 0, link_bytes: 0, warnings: [], zip_notes: [], gpus: [big(), small(), gpu()], gpus_message: null,
  needs: { vram_gb: 20, unknown: null }, order: { priority: 'high', countries: [], cpu: 4, ram_gb: 24, disk_gb: 60, window_hours: 8, moves: 5 }, goes_on: { states: true, every: '250 steps' }, upload_text: 'About 1 KB goes up.',
  bucket: { default: 'mine/bucket', signed_in: true }, can_send: true, local: true, ...o
})

export const saladAccount = (o: Partial<SaladAccount> = {}): SaladAccount => ({
  ready: true, key: true, organization: 'my-org', project: 'my-project', from_env: [], portal: 'https://portal.salad.com', open: 0, per_hour: 0, others: 0, message: null, local: true, ...o
})

export const saladSend = (o: Partial<SaladSend> = {}): SaladSend => ({
  id: 's1', job: 'my-lora', created: 1, label: 'rulz-trainer-abcd1234', state: 'running', step: 'run',
  steps: [{ key: 'rent', label: 'Order the machine', state: 'done', text: null, frac: null, started: 1, ended: 2 }, { key: 'run', label: 'Run', state: 'going', text: 'Step 10 of 100', frac: 0.1, started: 3, ended: null }],
  error: null, warnings: [], stopping: false, per_hour: 0.25, result: null, machine: 'salad:rulz-trainer-abcd1234', run_id: null, moves: 0, moved: null, between: false, actions: { cancel: false, stop: true, dismiss: false }, ...o
})

export const saladMachine = (o: Partial<SaladMachine> = {}): SaladMachine => ({
  id: 'salad:rulz-trainer-abcd1234', project: 'aaaa1111', label: 'rulz-trainer-abcd1234', gpu: 'RTX 3090 (24 GB)', state: 'running', want: 'run', on: true, open: true, ours: true, send: 's1', job: 'my-lora',
  price: 0.25, limit: 5, starts: 1, created: 1, running: o.on === false ? 0 : 1, spent: 1.25, window_hours: 8, ends_at: null, alert: null, message: null, can_forget: false, moves: 0, moves_max: 5, left_alone: false, ...o
})
