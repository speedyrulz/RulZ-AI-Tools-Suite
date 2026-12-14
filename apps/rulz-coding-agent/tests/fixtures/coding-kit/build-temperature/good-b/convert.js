function toF(c) {
  return Math.round((c * 1.8 + 32) * 10) / 10
}
document.querySelector('#convert').onclick = function () {
  const text = document.querySelector('#celsius').value
  const ok = /^\s*-?\d+(\.\d+)?\s*$/.test(text)
  document.querySelector('#answer').hidden = !ok
  document.querySelector('#error').hidden = ok
  if (ok) document.querySelector('#f').textContent = toF(parseFloat(text)).toFixed(1)
}
