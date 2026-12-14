const val = (id) => document.getElementById(id).value.trim()
const cents = (x) => (Math.round(x * 100 + 1e-9) / 100).toFixed(2)
document.getElementById('calc').addEventListener('click', () => {
  const lines = document.getElementById('lines')
  lines.textContent = ''
  const bill = Number(val('bill')), pct = Number(val('tip-percent')), people = Number(val('people'))
  const add = (t) => { const li = document.createElement('li'); li.textContent = t; lines.appendChild(li) }
  if (val('bill') === '' || val('tip-percent') === '' || isNaN(bill) || isNaN(pct) || !(people >= 1 && people % 1 === 0)) return add('Please enter valid numbers')
  const tip = (bill * pct) / 100
  add('Tip: $' + cents(tip))
  add('Total: $' + cents(bill + tip))
  add('Per person: $' + cents((bill + tip) / people))
})
