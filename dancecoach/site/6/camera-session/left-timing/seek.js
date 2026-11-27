const video = document.querySelector('video');
const status = document.querySelector('[role=status]');
let stopAt = null;
for (const button of document.querySelectorAll('[data-time]')) {
  button.onclick = () => {
    stopAt = null;
    video.pause();
    video.currentTime = Number(button.dataset.time);
    status.textContent = button.textContent + ' · video ' + video.currentTime.toFixed(2) + ' s';
  };
}
document.querySelector('#interval').onclick = async () => {
  video.currentTime = 0.66;
  stopAt = 2.56;
  status.textContent = 'Playing the detected interval.';
  try { await video.play(); } catch { status.textContent = 'Press play to replay the selected interval.'; }
};
video.addEventListener('timeupdate', () => {
  if (stopAt !== null && video.currentTime >= stopAt) {
    const end = stopAt;
    stopAt = null;
    video.pause();
    video.currentTime = end;
    status.textContent = 'End of detected interval.';
  }
});
