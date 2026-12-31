// Made-up computer for the screenshots, given to an Electron app with `electron -r <this file> <app>`: the name "demo-pc"
// instead of the real one (the Coding Agent's pairing QR code holds it) and 21 of 96 GB of RAM in use.
const os = require('node:os')

const GiB = 1024 ** 3
os.hostname = () => 'demo-pc'
os.totalmem = () => 96 * GiB
os.freemem = () => 75 * GiB
require('node:module').syncBuiltinESMExports() // also for ES imports of node:os
process.env.COMPUTERNAME = 'demo-pc' // for programs the app starts
