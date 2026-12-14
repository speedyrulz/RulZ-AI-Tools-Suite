const FRUITS = ['Apple', 'Banana', 'Cherry', 'Mango', 'Orange', 'Grape']

function matching(query) {
  const q = query.trim().toLowerCase()
  return FRUITS.filter((name) => name.toLowerCase().indexOf(q) !== -1)
}

function render() {
  const shown = matching(document.getElementById('filter').value)
  const list = document.getElementById('fruits')
  list.innerHTML = ''
  for (const name of shown) {
    const li = document.createElement('li')
    li.textContent = name
    list.appendChild(li)
  }
  document.getElementById('count').textContent = `Showing ${shown.length} of ${FRUITS.length}`
}

document.getElementById('filter').addEventListener('input', render)
render()
