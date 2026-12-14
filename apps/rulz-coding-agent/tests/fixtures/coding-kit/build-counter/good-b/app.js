const state = { count: 0 }
function render() {
  document.querySelector('#value').innerHTML = String(state.count)
}
document.addEventListener('click', (e) => {
  const id = e.target.id
  if (id === 'inc') state.count += 1
  else if (id === 'dec') state.count -= 1
  else if (id === 'reset') state.count = 0
  else return
  render()
})
render()
