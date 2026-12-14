document.querySelectorAll('.tabs button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('show', p.id === btn.dataset.panel))
    document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('active', b === btn))
  })
})
