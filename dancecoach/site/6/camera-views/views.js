const time = document.querySelector('#time');
const coverage = document.querySelector('#coverage');
const subject = document.querySelector('#subject');
const names = ['pelvis','left hip','right hip','lumbar spine','left knee','right knee','thoracic spine','left ankle','right ankle','chest','left toe','right toe','neck','left shoulder (13)','right shoulder (14)','head','left shoulder (16)','right shoulder (17)','left elbow','right elbow','left wrist','right wrist'];
let paired;
let measurements;
function sync() {
  const selected = [];
  for (const input of document.querySelectorAll('fieldset input')) {
    const figure = document.getElementById(input.value);
    figure.hidden = !input.checked;
    if (input.checked) {
      selected.push(input.value);
      const src = (subject.value === 'solo' ? '' : 'pair/') + input.value + '/' + time.value;
      const image = figure.querySelector('img');
      if (image.getAttribute('src') !== src) image.src = src;
    }
  }
  document.getElementById('empty').hidden = selected.length > 0;
  coverage.hidden = !selected.length;
  if (subject.value !== 'solo' && selected.length) {
    if (!paired) {
      coverage.textContent = 'Two-dancer visibility measurements are unavailable.';
      return;
    }
    const views = selected.map(camera => paired[subject.value][camera][time.value]);
    const blocked = [];
    let visible = 0;
    let shared = 0;
    for (const [index, name] of names.entries()) {
      const count = views.filter(view => view[index] === 'target_marker').length;
      if (count > 0) visible++;
      if (count > 1) shared++;
      if (views.some(view => view[index] === 'cross_person_occluded')) blocked.push(name);
    }
    coverage.textContent = visible + ' of 22 joint centers are visible. ' + shared +
      ' are visible from at least two selected cameras. Centers blocked by the other dancer in one or more selected views: ' +
      (blocked.join(', ') || 'none') + '.';
  } else if (measurements && selected.length) {
    const [visible, stereo] = measurements.groups[selected.sort().join(',')][time.value];
    coverage.textContent = visible + ' of ' + measurements.markers + ' joint centers are visible. ' +
      stereo + ' are visible from at least two selected cameras.';
  }
}
document.addEventListener('change', sync);
sync();
fetch('coverage.json').then(response => {
  if (!response.ok) throw Error();
  return response.json();
}).then(data => {
  measurements = data;
  sync();
}).catch(() => { coverage.textContent = 'Joint visibility measurements are unavailable.'; });

fetch('pair/visibility.json').then(response => {
  if (!response.ok) throw Error();
  return response.json();
}).then(data => { paired = data; sync(); }).catch(() => { sync(); });
