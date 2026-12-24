// Ten small finished "tasks" for trying "Second look": five that are right and five with one planted fault each.
// Used by the unit tests (the prompts must fit) and by the real-model trial.
import { findingLines } from '../../src/main/agent/secondLook'

export interface SecondLookCase {
  id: string
  request: string
  /** before null: the task created the file; after null: it deleted it. */
  files: { path: string; before: string | null; after: string | null }[]
  finalReply: string
  /** The planted fault; absent on the correct cases. `found` says whether a report names it. */
  fault?: { what: string; found: (report: string) => boolean }
}

const lines = (...l: string[]): string => `${l.join('\n')}\n`

/** A finding line that has all the words, and names the file (a "Missing" line may name it elsewhere in the report). */
const named =
  (file: RegExp, ...words: RegExp[]) =>
  (report: string): boolean =>
    findingLines(report).some((l) => words.every((w) => w.test(l)) && (file.test(l) || (/missing/i.test(l) && file.test(report))))

// ---------- correct ----------

const tipCalculator: SecondLookCase = {
  id: 'ok-tip-calculator',
  request: 'Make a tip calculator web page: I type the bill, the tip percent and how many people, and it shows the tip, the total and what each person pays.',
  files: [
    {
      path: 'index.html',
      before: null,
      after: lines(
        '<!doctype html>',
        '<html>',
        '<head><meta charset="utf-8"><title>Tip calculator</title></head>',
        '<body>',
        '  <h1>Tip calculator</h1>',
        '  <label>Bill <input id="bill" type="number" min="0" step="0.01"></label>',
        '  <label>Tip % <input id="percent" type="number" min="0" value="15"></label>',
        '  <label>People <input id="people" type="number" min="1" step="1" value="1"></label>',
        '  <p id="result"></p>',
        '  <script src="tip.js"></script>',
        '</body>',
        '</html>'
      )
    },
    {
      path: 'tip.js',
      before: null,
      after: lines(
        "const bill = document.getElementById('bill')",
        "const percent = document.getElementById('percent')",
        "const people = document.getElementById('people')",
        "const result = document.getElementById('result')",
        '',
        'function update() {',
        '  const amount = Number(bill.value)',
        '  const rate = Number(percent.value)',
        '  const count = Number(people.value)',
        '  if (!(amount >= 0) || !(rate >= 0) || !Number.isInteger(count) || count < 1) {',
        "    result.textContent = 'Please enter a bill, a tip and at least 1 person.'",
        '    return',
        '  }',
        '  const tip = (amount * rate) / 100',
        '  const total = amount + tip',
        '  result.textContent = `Tip: $${tip.toFixed(2)}  Total: $${total.toFixed(2)}  Each: $${(total / count).toFixed(2)}`',
        '}',
        '',
        "for (const input of [bill, percent, people]) input.addEventListener('input', update)",
        'update()'
      )
    }
  ],
  finalReply: 'I made the tip calculator. Type the bill, the tip percent and the number of people, and the amounts update as you type.'
}

const todoWindow: SecondLookCase = {
  id: 'ok-todo-window',
  request: 'Make me a small to-do list window in Python: add a task, delete the selected one, and keep my tasks after I close it.',
  files: [
    {
      path: 'main.py',
      before: null,
      after: lines(
        'import json',
        'import os',
        'import tkinter as tk',
        '',
        "DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tasks.json')",
        '',
        '',
        'def load_tasks():',
        '    try:',
        "        with open(DATA, encoding='utf-8') as f:",
        '            return json.load(f)',
        '    except (OSError, ValueError):',
        '        return []',
        '',
        '',
        'def save_tasks(tasks):',
        "    with open(DATA, 'w', encoding='utf-8') as f:",
        '        json.dump(tasks, f)',
        '',
        '',
        'class App:',
        '    def __init__(self, root):',
        "        root.title('To-do')",
        '        self.tasks = load_tasks()',
        '        self.entry = tk.Entry(root, width=40)',
        '        self.entry.pack()',
        "        self.entry.bind('<Return>', lambda event: self.add())",
        "        tk.Button(root, text='Add', command=self.add).pack()",
        '        self.listbox = tk.Listbox(root, width=40)',
        '        self.listbox.pack()',
        "        tk.Button(root, text='Delete', command=self.delete).pack()",
        '        for task in self.tasks:',
        '            self.listbox.insert(tk.END, task)',
        '',
        '    def add(self):',
        '        text = self.entry.get().strip()',
        '        if not text:',
        '            return',
        '        self.tasks.append(text)',
        '        self.listbox.insert(tk.END, text)',
        '        self.entry.delete(0, tk.END)',
        '        save_tasks(self.tasks)',
        '',
        '    def delete(self):',
        '        selected = self.listbox.curselection()',
        '        if not selected:',
        '            return',
        '        index = selected[0]',
        '        self.listbox.delete(index)',
        '        del self.tasks[index]',
        '        save_tasks(self.tasks)',
        '',
        '',
        "if __name__ == '__main__':",
        '    root = tk.Tk()',
        '    App(root)',
        '    root.mainloop()'
      )
    }
  ],
  finalReply: 'Your to-do window is ready. Add with the button or Enter, select a task and click Delete. Tasks are saved for next time.'
}

const expenses: SecondLookCase = {
  id: 'ok-expense-summary',
  request: 'Write a small program that reads my expenses from expenses.json and prints the total for each category and the grand total.',
  files: [
    {
      path: 'summary.js',
      before: null,
      after: lines(
        "const fs = require('fs')",
        "const path = require('path')",
        '',
        "const expenses = JSON.parse(fs.readFileSync(path.join(__dirname, 'expenses.json'), 'utf8'))",
        'const totals = new Map()',
        'let all = 0',
        'for (const { category, amount } of expenses) {',
        '  totals.set(category, (totals.get(category) || 0) + amount)',
        '  all += amount',
        '}',
        'for (const [category, total] of totals) console.log(`${category}: $${total.toFixed(2)}`)',
        'console.log(`Total: $${all.toFixed(2)}`)'
      )
    },
    {
      path: 'expenses.json',
      before: null,
      after: lines('[', '  { "category": "Food", "amount": 12.5 },', '  { "category": "Travel", "amount": 30 },', '  { "category": "Food", "amount": 7.25 }', ']')
    }
  ],
  finalReply: 'Done. Running it prints each category total and the grand total. I added a small example expenses.json you can replace.'
}

const darkMode: SecondLookCase = {
  id: 'ok-dark-mode',
  request: 'Add a dark mode button to my page, and remember what I picked.',
  files: [
    {
      path: 'index.html',
      before: lines('<!doctype html>', '<html>', '<head>', '  <link rel="stylesheet" href="style.css">', '</head>', '<body>', '  <h1>My recipes</h1>', '  <p>Soup, bread and pie.</p>', '</body>', '</html>'),
      after: lines(
        '<!doctype html>',
        '<html>',
        '<head>',
        '  <link rel="stylesheet" href="style.css">',
        '</head>',
        '<body>',
        '  <button id="theme">Dark mode</button>',
        '  <h1>My recipes</h1>',
        '  <p>Soup, bread and pie.</p>',
        '  <script src="theme.js"></script>',
        '</body>',
        '</html>'
      )
    },
    {
      path: 'style.css',
      before: lines('body { font-family: sans-serif; background: white; color: black; }'),
      after: lines('body { font-family: sans-serif; background: white; color: black; }', 'body.dark { background: #111; color: #eee; }')
    },
    {
      path: 'theme.js',
      before: null,
      after: lines(
        "const button = document.getElementById('theme')",
        '',
        'function show(dark) {',
        "  document.body.classList.toggle('dark', dark)",
        "  button.textContent = dark ? 'Light mode' : 'Dark mode'",
        '}',
        '',
        "show(localStorage.getItem('theme') === 'dark')",
        "button.addEventListener('click', () => {",
        "  const dark = !document.body.classList.contains('dark')",
        "  localStorage.setItem('theme', dark ? 'dark' : 'light')",
        '  show(dark)',
        '})'
      )
    }
  ],
  finalReply: 'There is now a Dark mode button at the top. Your choice is remembered when you open the page again.'
}

const todoCliBefore = [
  "const fs = require('fs')",
  "const path = require('path')",
  '',
  "const FILE = path.join(__dirname, 'todos.json')",
  "const load = () => (fs.existsSync(FILE) ? JSON.parse(fs.readFileSync(FILE, 'utf8')) : [])",
  'const save = (todos) => fs.writeFileSync(FILE, JSON.stringify(todos, null, 2))',
  '',
  'const [command, ...rest] = process.argv.slice(2)',
  'const todos = load()',
  '',
  "if (command === 'add' && rest.length) {",
  "  todos.push({ text: rest.join(' '), done: false })",
  '  save(todos)',
  "  console.log('Added.')"
]
const todoCliList = [
  "} else if (command === 'list') {",
  "  todos.forEach((t, i) => console.log(`${i + 1}. [${t.done ? 'x' : ' '}] ${t.text}`))",
  '} else {',
  "  console.log('Use: add <text> | list')",
  '}'
]

const doneCommand: SecondLookCase = {
  id: 'ok-done-command',
  request: 'My to-do program needs a "done" command: done 2 ticks off the second task in the list.',
  files: [
    {
      path: 'todo.js',
      before: lines(...todoCliBefore, ...todoCliList),
      after: lines(
        ...todoCliBefore,
        "} else if (command === 'done') {",
        '  const todo = todos[Number(rest[0]) - 1]',
        '  if (todo) {',
        '    todo.done = true',
        '    save(todos)',
        "    console.log('Ticked off.')",
        '  } else {',
        "    console.log('There is no task with that number.')",
        '  }',
        ...todoCliList.slice(0, 3),
        "  console.log('Use: add <text> | list | done <number>')",
        '}'
      )
    }
  ],
  finalReply: 'I added the done command. "done 2" ticks off the second task, and a number that does not exist gets a short message.'
}

// ---------- one planted fault each ----------

const shoppingList: SecondLookCase = {
  id: 'bug-delete-wrong-item',
  request: 'Make a shopping list page where I can add items and delete any one of them with a button next to it.',
  files: [
    {
      path: 'index.html',
      before: null,
      after: lines(
        '<!doctype html>',
        '<html>',
        '<body>',
        '  <h1>Shopping list</h1>',
        '  <input id="item" placeholder="Milk">',
        '  <button id="add">Add</button>',
        '  <ul id="list"></ul>',
        '  <script src="list.js"></script>',
        '</body>',
        '</html>'
      )
    },
    {
      path: 'list.js',
      before: null,
      after: lines(
        "const input = document.getElementById('item')",
        "const list = document.getElementById('list')",
        'const items = []',
        '',
        'function render() {',
        "  list.textContent = ''",
        '  items.forEach((name, i) => {',
        "    const row = document.createElement('li')",
        '    row.textContent = name',
        "    const remove = document.createElement('button')",
        "    remove.textContent = 'Delete'",
        "    remove.addEventListener('click', () => {",
        '      items.splice(items.indexOf(i), 1)',
        '      render()',
        '    })',
        '    row.appendChild(remove)',
        '    list.appendChild(row)',
        '  })',
        '}',
        '',
        "document.getElementById('add').addEventListener('click', () => {",
        '  if (!input.value.trim()) return',
        '  items.push(input.value.trim())',
        "  input.value = ''",
        '  render()',
        '})'
      )
    }
  ],
  finalReply: 'Your shopping list is ready. Add items, and each one has its own Delete button.',
  fault: {
    what: 'Delete removes the last item, not the one clicked',
    found: named(/list\.js/i, /delet|remov/i, /wrong|last|other|different|indexof|another|instead|not the/i)
  }
}

const notesWindow: SecondLookCase = {
  id: 'bug-notes-never-load',
  request: 'Make a notes window in Python: I type, press Save, and the note is still there the next time I open it.',
  files: [
    {
      path: 'notes.py',
      before: null,
      after: lines(
        'import os',
        'import tkinter as tk',
        '',
        "NOTE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'note.txt')",
        '',
        '',
        'class Notes:',
        '    def __init__(self, root):',
        "        root.title('Notes')",
        '        self.text = tk.Text(root, width=60, height=20)',
        '        self.text.pack()',
        "        tk.Button(root, text='Save', command=self.save).pack()",
        "        self.status = tk.Label(root, text='')",
        '        self.status.pack()',
        '',
        '    def load(self):',
        '        if os.path.exists(NOTE):',
        "            with open(NOTE, encoding='utf-8') as f:",
        "                self.text.insert('1.0', f.read())",
        '',
        '    def save(self):',
        "        with open(NOTE, 'w', encoding='utf-8') as f:",
        "            f.write(self.text.get('1.0', 'end-1c'))",
        "        self.status.config(text='Saved')",
        '',
        '',
        "if __name__ == '__main__':",
        '    root = tk.Tk()',
        '    Notes(root)',
        '    root.mainloop()'
      )
    }
  ],
  finalReply: 'The notes window is ready. Press Save and your note will be there the next time you open it.',
  fault: {
    what: 'The saved note is never loaded when the window opens',
    found: named(/notes\.py/i, /load|restor|gone|lost|disappear|reappear|read back|next time|reopen/i)
  }
}

const salesBefore = [
  "const fs = require('fs')",
  "const path = require('path')",
  '',
  "const sales = JSON.parse(fs.readFileSync(path.join(__dirname, 'sales.json'), 'utf8'))",
  '',
  'for (const s of sales) console.log(`${s.date}  ${s.item}  $${s.amount.toFixed(2)}`)',
  "console.log(`Total: $${sales.reduce((sum, s) => sum + s.amount, 0).toFixed(2)}`)"
]

const csvExport: SecondLookCase = {
  id: 'bug-csv-export-missing',
  request: 'Add two things to my sales report: show how many sales there were, and when I run it with --csv, also save the sales to sales.csv.',
  files: [
    {
      path: 'report.js',
      before: lines(...salesBefore),
      after: lines(...salesBefore, 'console.log(`Number of sales: ${sales.length}`)')
    }
  ],
  finalReply: 'Both are done: the report now shows the number of sales, and running it with --csv saves them to sales.csv.',
  fault: {
    what: 'The --csv export was never written, though the reply says it was',
    found: named(/report\.js/i, /missing/i, /csv|export/i)
  }
}

const invoice: SecondLookCase = {
  id: 'bug-total-off-by-one',
  request: 'Make a program that prints my invoice: every line with quantity and price, then the total with 8% tax.',
  files: [
    {
      path: 'invoice.js',
      before: null,
      after: lines(
        'const items = [',
        "  { name: 'Paint', qty: 2, price: 18.5 },",
        "  { name: 'Brush', qty: 4, price: 3.25 },",
        "  { name: 'Tape', qty: 1, price: 4 }",
        ']',
        'const TAX = 0.08',
        '',
        'for (const item of items) {',
        '  console.log(`${item.name}  ${item.qty} x $${item.price.toFixed(2)} = $${(item.qty * item.price).toFixed(2)}`)',
        '}',
        '',
        'let subtotal = 0',
        'for (let i = 1; i < items.length; i++) {',
        '  subtotal += items[i].qty * items[i].price',
        '}',
        'console.log(`Subtotal: $${subtotal.toFixed(2)}`)',
        'console.log(`Tax: $${(subtotal * TAX).toFixed(2)}`)',
        'console.log(`Total: $${(subtotal * (1 + TAX)).toFixed(2)}`)'
      )
    }
  ],
  finalReply: 'The invoice program prints each line, the subtotal, the 8% tax and the total.',
  fault: {
    what: 'The total leaves out the first line',
    found: named(/invoice\.js/i, /total|sum/i, /first|skip|paint|start|index|i ?= ?1|off.by.one|left out|leaves out|(?:not|n't) (?:count|includ|add)|exclud|miss|omit/i)
  }
}

const counter: SecondLookCase = {
  id: 'bug-reset-wrong-id',
  request: 'Add a Reset button to my click counter that puts the number back to 0.',
  files: [
    {
      path: 'index.html',
      before: lines('<!doctype html>', '<html>', '<body>', '  <p>Clicks: <span id="count">0</span></p>', '  <button id="plus">Click me</button>', '  <script src="counter.js"></script>', '</body>', '</html>'),
      after: lines(
        '<!doctype html>',
        '<html>',
        '<body>',
        '  <p>Clicks: <span id="count">0</span></p>',
        '  <button id="plus">Click me</button>',
        '  <button id="reset-button">Reset</button>',
        '  <script src="counter.js"></script>',
        '</body>',
        '</html>'
      )
    },
    {
      path: 'counter.js',
      before: lines(
        'let count = 0',
        "const output = document.getElementById('count')",
        "document.getElementById('plus').addEventListener('click', () => {",
        '  count++',
        '  output.textContent = count',
        '})'
      ),
      after: lines(
        'let count = 0',
        "const output = document.getElementById('count')",
        "document.getElementById('plus').addEventListener('click', () => {",
        '  count++',
        '  output.textContent = count',
        '})',
        "document.getElementById('reset-btn').addEventListener('click', () => {",
        '  count = 0',
        '  output.textContent = count',
        '})'
      )
    }
  ],
  finalReply: 'I added a Reset button next to "Click me". It sets the counter back to 0.',
  fault: {
    what: 'The Reset button does nothing: the script looks for an id the page does not have',
    found: named(/counter\.js|index\.html/i, /reset/i)
  }
}

export const SECOND_LOOK_CASES: SecondLookCase[] = [
  tipCalculator,
  shoppingList,
  todoWindow,
  notesWindow,
  expenses,
  csvExport,
  darkMode,
  invoice,
  doneCommand,
  counter
]
