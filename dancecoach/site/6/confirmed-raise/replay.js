const player = document.querySelector('#raise');
const status = document.querySelector('[role="status"]');
for (const button of document.querySelectorAll('[data-src]')) {
  button.addEventListener('click', async () => {
    const src = button.dataset.src;
    if (player.getAttribute('src') !== src) player.src = src;
    player.currentTime = 0;
    status.textContent = src === 'fitted-whole.mp4' ? 'Showing the whole raise.' : 'Showing the cited interval.';
    try {
      await player.play();
    } catch (error) {
      if (error.name !== 'AbortError') status.textContent = 'Use the video controls to start playback.';
    }
  });
}
