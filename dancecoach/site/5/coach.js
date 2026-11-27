const form = document.querySelector('form');
const transcript = document.querySelector('#history');
const player = document.querySelector('video');
const statusLine = document.querySelector('#status');
const key = 'dancecoach.comparison.phrase-v2.v1';
let turns = JSON.parse(sessionStorage.getItem(key) || '[]');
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
    button.onclick = () => { player.currentTime = event.start_s; player.play(); };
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
  statusLine.textContent = 'Comparing the repetitions…';
  try {
    const result = await fetch('../comparison-chat', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,history:turns.slice(-4)})});
    if (!result.ok) throw Error();
    const turn = {question, ...await result.json()};
    display(turn); turns.push(turn);
    sessionStorage.setItem(key,JSON.stringify(turns)); form.reset(); statusLine.textContent = '';
  } catch {statusLine.textContent = 'The coach could not answer. Please retry.';}
  finally {button.disabled = false;}
};
