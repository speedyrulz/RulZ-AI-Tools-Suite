function check(id, ok, message) {
  document.getElementById(id + '-err').textContent = ok ? '' : message
  return ok
}
document.getElementById('submit').addEventListener('click', function () {
  var name = document.getElementById('name').value
  var email = document.getElementById('email').value
  var age = document.getElementById('age').value
  var at = email.indexOf('@')
  var emailOk = at > 0 && email.slice(at + 1).indexOf('.') > 0 && email.slice(at + 1).indexOf('@') < 0
  var ageOk = /^\d+$/.test(age.trim()) && +age >= 13 && +age <= 120
  var a = check('name', name.trim() !== '', 'Name is required')
  var b = check('email', emailOk, 'Email is not valid')
  var c = check('age', ageOk, 'Age must be between 13 and 120')
  document.getElementById('done').textContent = a && b && c ? 'Thanks, ' + name + '!' : ''
})
