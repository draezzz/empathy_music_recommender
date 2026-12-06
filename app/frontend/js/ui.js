// Shared UI pieces: icons, generated cover art, app shell (sidebar / tab bar / top bar).

const P = {
  home: '<path d="M3 11l9-8 9 8v9a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>',
  listen: '<path d="M3 18v-6a9 9 0 0 1 18 0v6"/><path d="M21 19a2 2 0 0 1-2 2h-1v-6h3zM3 19a2 2 0 0 0 2 2h1v-6H3z"/>',
  music: '<path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>',
  about: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
  lock: '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
  play: '<path d="M8 5.5v13l10.5-6.5z" fill="currentColor"/>',
  pause: '<rect x="6.5" y="5" width="3.5" height="14" rx="1" fill="currentColor"/><rect x="14" y="5" width="3.5" height="14" rx="1" fill="currentColor"/>',
  next: '<path d="M5 5.5v13l10-6.5z" fill="currentColor"/><path d="M19 5v14"/>',
  replay: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
  vol: '<path d="M11 5L6 9H2v6h4l5 4z" fill="currentColor"/><path d="M15.5 8.5a5 5 0 0 1 0 7M19 5a10 10 0 0 1 0 14"/>',
  mute: '<path d="M11 5L6 9H2v6h4l5 4z" fill="currentColor"/><path d="M22 9l-6 6M16 9l6 6"/>',
  heart: '<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21l7.8-7.5 1-1.1a5.5 5.5 0 0 0 0-7.8z"/>',
  x: '<path d="M18 6L6 18M6 6l12 12"/>',
  check: '<path d="M20 6L9 17l-5-5"/>',
  clock: '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
  skip: '<path d="M5 4l10 8-10 8z"/><path d="M19 5v14"/>',
  sliders: '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
  arrow: '<path d="M5 12h14M13 5l7 7-7 7"/>',
  list: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
  logout: '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/>',
};

export function icon(name, cls = "") {
  return `<svg class="ic ${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${P[name] || ""}</svg>`;
}

/** Deterministic gradient "cover art" per track (FMA has no artwork in the pool). */
export function artStyle(id) {
  const h1 = (id * 47) % 360, h2 = (h1 + 70 + (id % 7) * 20) % 360, h3 = (h1 + 200) % 360;
  const x = 20 + (id % 5) * 12, y = 15 + (id % 4) * 15;
  return `background:
    radial-gradient(circle at ${x}% ${y}%, hsl(${h2} 95% 72% / .95), transparent 42%),
    radial-gradient(circle at ${100 - x}% ${100 - y / 2}%, hsl(${h3} 90% 62% / .85), transparent 48%),
    linear-gradient(140deg, hsl(${h1} 80% 46%), hsl(${(h1 + 40) % 360} 70% 22%));`;
}

export const NEED_ICONS = { wind_down: "🌙", focus: "🎧", energize: "⚡", no_change: "✨" };

// ---------------------------------------------------------------- app shell
const NAV = [
  { id: "home", label: "Home", icon: "home" },
  { id: "listen", label: "Listening", icon: "listen" },
  { id: "music", label: "Your music", icon: "music" },
  { id: "about", label: "Study info", icon: "about" },
];

/**
 * shell({active, mode, title, userId, musicUnlocked, onNav})
 *   mode "hidden": no navigation (consent / ID screens)
 *   mode "locked": only the active item is usable (during a session or questionnaire)
 *   mode "free":   normal navigation
 */
export function shell({ active = null, mode = "free", title = "", userId = null, musicUnlocked = false, onNav = () => {},
                        onSignOut = null }) {
  const shellEl = document.getElementById("shell");
  shellEl.classList.toggle("no-nav", mode === "hidden");
  document.body.classList.toggle("has-tabbar", mode === "free");   // phones: no tab bar while navigation is locked
  document.getElementById("toptitle").innerHTML = title;

  const chip = document.getElementById("pidchip");
  chip.hidden = !userId;
  if (userId) {
    chip.innerHTML = `<span class="avatar">${userId.slice(2, 3)}</span><span class="pid-text">${userId}</span>${icon("logout", "chip-out")}`;
    chip.title = "Sign out";
    chip.setAttribute("role", "button");
    chip.tabIndex = 0;
    chip.onclick = onSignOut;
    chip.onkeydown = (e) => { if ((e.key === "Enter" || e.key === " ") && onSignOut) { e.preventDefault(); onSignOut(); } };
  }

  const items = NAV.map((n) => {
    const locked = (mode === "locked" && n.id !== active) || (n.id === "music" && !musicUnlocked) || (n.id === "listen" && active !== "listen");
    return `<button class="nav-item ${n.id === active ? "active" : ""} ${locked ? "locked" : ""}" data-nav="${n.id}"
              ${n.id === active ? 'aria-current="page"' : ""} ${locked ? 'aria-disabled="true"' : ""}>
              ${icon(n.icon)}<span>${n.label}</span>${locked && n.id !== "listen" ? icon("lock", "lock") : ""}</button>`;
  }).join("");
  for (const id of ["nav", "tabbar"]) {
    const el = document.getElementById(id);
    el.innerHTML = mode === "hidden" ? "" : items;
    el.querySelectorAll(".nav-item").forEach((b) => (b.onclick = () => onNav(b.dataset.nav, b.classList.contains("locked"))));
  }
  const foot = document.getElementById("sidefoot");
  foot.innerHTML = (mode === "locked"
    ? `<div class="side-note">${icon("lock")} Navigation pauses during a session. Signing out saves your progress.</div>` : "")
    + (mode !== "hidden" && onSignOut ? `<button class="nav-item signout" id="signout">${icon("logout")}<span>Sign out</span></button>` : "");
  if (foot.querySelector("#signout")) foot.querySelector("#signout").onclick = onSignOut;
}
