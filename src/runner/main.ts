import { version } from '../../package.json'
import { EXIT, logLastError, readArgs, runnerLog, serve } from './service'

// The workflow runner (docs/workflow-runner.md): its own program file, out/main/runner.js, started by the launcher with
// its own program in Node mode. Nothing here may import Electron, which does not exist in that mode.

const args = readArgs(process.argv.slice(2))
// (process.exit, so that the input of a command that still runs closes now: for it, the runner is gone)
if (!args) process.exit(EXIT.usage)
else {
  const log = runnerLog(args.folder)
  logLastError(process, log, (code) => process.exit(code))
  void serve({ ...args, version, log }).then((code) => process.exit(code))
}
