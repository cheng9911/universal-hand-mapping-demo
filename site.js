const players = [...document.querySelectorAll("[data-player] video")];

for (const video of players) {
  const poster = video.previousElementSibling;
  const play = poster.querySelector(".play");

  play.addEventListener("click", (event) => {
    if (!video.canPlayType("video/mp4") || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    poster.hidden = true;
    video.hidden = false;
    video.focus();
    video.play().catch(() => {
      // Native controls remain available if the browser requires another gesture.
    });
  });

  video.addEventListener("play", () => {
    for (const other of players) {
      if (other !== video) other.pause();
    }
  });
}
