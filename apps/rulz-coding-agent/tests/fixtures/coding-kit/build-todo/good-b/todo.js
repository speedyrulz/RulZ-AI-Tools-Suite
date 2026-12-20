const todos = document.querySelector('#todos')
const count = () => { document.querySelector('#n').textContent = todos.children.length }
document.querySelector('#f').addEventListener('submit', (e) => {
  e.preventDefault()
  const field = document.querySelector('#todo-input')
  if (!field.value.trim()) return
  const li = document.createElement('li')
  li.innerHTML = '<span></span> <button type="button">Remove</button>'
  li.querySelector('span').textContent = field.value.trim()
  li.querySelector('button').addEventListener('click', () => { li.remove(); count() })
  todos.appendChild(li)
  field.value = ''
  count()
})
