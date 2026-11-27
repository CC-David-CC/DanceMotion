const form = document.querySelector('form');
const transcript = document.querySelector('#history');
const frame = document.querySelector('#frame');
frame.oninput = () => { document.querySelector('#views').src = frame.value + '.jpg'; };
const statusLine = document.querySelector('#status');
const key = 'dancecoach.occlusion.step61.v1';
let turns = JSON.parse(sessionStorage.getItem(key) || '[]');
const subject = document.querySelector('#subject');
const changes = JSON.parse(sessionStorage.getItem(key + '.subjects') || '[]');
subject.value = changes.at(-1)?.subject || '';
subject.onchange = () => {
  changes.push({subject:subject.value, frame:Number(frame.value), afterTurn:turns.length});
  sessionStorage.setItem(key + '.subjects', JSON.stringify(changes));
};
function display(turn) {
  const article = document.createElement('article');
  const question = document.createElement('strong');
  question.textContent = turn.question;
  const answer = document.createElement('p');
  answer.textContent = turn.answer;
  article.append(question, answer);
  for (const event of turn.events) {
    const button = document.createElement('button');
    button.textContent = event.label + ' · ' + event.start_s + ' s';
    button.onclick = () => { const frame = document.querySelector('#frame'); frame.value = event.frame; frame.dispatchEvent(new Event('input')); };
    article.append(button);
  }
  transcript.append(article);
}
turns.forEach(display);
form.onsubmit = async e => {
  e.preventDefault();
  const question = form.querySelector('textarea').value.trim();
  if (!question) return;
  const button = form.querySelector('button');
  button.disabled = true;
  statusLine.textContent = 'Reading the camera observations…';
  try {
    const result = await fetch('../occlusion-chat', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,history:turns.slice(-4),subject:subject.value,frame:Number(frame.value)})});
    if (!result.ok) throw Error();
    const turn = {question, ...await result.json()};
    display(turn); turns.push(turn);
    sessionStorage.setItem(key,JSON.stringify(turns)); form.reset(); statusLine.textContent = '';
  } catch {statusLine.textContent = 'The coach could not answer. Please retry.';}
  finally {button.disabled = false;}
};
