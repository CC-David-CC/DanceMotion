const crossings = document.querySelector('#crossings');
crossings.addEventListener('click', event => {
  const button = event.target.closest('button[data-frame]');
  if (!button) return;
  const video = document.querySelector('video');
  video.pause();
  video.currentTime = Number(button.dataset.frame) / 50;
});
