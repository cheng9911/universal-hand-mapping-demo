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

// Resolve old section links and keep browser history usable without scrolling past the title.
const views = [...document.querySelectorAll("[data-view]")];
function showView() {
  const key = location.hash.slice(1);
  const active = views.find(link => link.dataset.view === key) ||
    views.find(link => link.dataset.view === "results" && key === "method") || views[0];
  for (const link of views) {
    const section = document.getElementById(link.dataset.view);
    section.hidden = link !== active;
    if (section.hidden) {
      link.removeAttribute("aria-current");
      section.querySelectorAll("video").forEach(video => video.pause());
    } else {
      link.setAttribute("aria-current", "page");
    }
  }
  window.scrollTo(0, 0);
}
for (const link of views) {
  link.addEventListener("click", event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (link.hash !== location.hash) history.pushState(null, "", link.hash);
    showView();
  });
}
window.addEventListener("hashchange", showView);
showView();
