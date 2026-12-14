const PRODUCTS = {
  apple: { name: 'Apple', price: 0.5 },
  bread: { name: 'Bread', price: 2.25 },
  cheese: { name: 'Cheese', price: 4 }
}

// How many of each product are in the cart, in the order they were first added.
const cart = []

function add(key) {
  const line = cart.find((l) => l.key === key)
  if (line) line.qty += 1
  else cart.push({ key, qty: 1 })
  render()
}

function cartTotal() {
  // In cents, so the sum stays exact.
  return cart.reduce((sum, line) => sum + Math.round(PRODUCTS[line.key].price * 100) * line.qty, 0) / 100
}

function render() {
  const list = document.getElementById('cart')
  list.innerHTML = ''
  for (const line of cart) {
    const li = document.createElement('li')
    li.textContent = `${PRODUCTS[line.key].name} x${line.qty}`
    list.appendChild(li)
  }
  document.getElementById('total').textContent = `Total: $${cartTotal().toFixed(2)}`
}

for (const key of Object.keys(PRODUCTS)) {
  document.getElementById(`add-${key}`).addEventListener('click', () => add(key))
}
render()
