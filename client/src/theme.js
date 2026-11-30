// Light or dark: the visitor's choice, remembered in their browser, or their system's
// setting until they choose. index.html applies it before the page draws (no flash);
// this switches it afterwards. data-bs-theme themes Bootstrap's parts to match.

const KEY = 'hibiki-theme';

function saved() {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null; // Storage refused (some private modes): the system decides.
  }
}

function apply(theme) {
  document.documentElement.dataset.theme = theme;
  document.documentElement.dataset.bsTheme = theme;
}

export function currentTheme() {
  return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
}

export function setTheme(theme) {
  apply(theme);
  try {
    localStorage.setItem(KEY, theme);
  } catch {
    // Not remembered, but still applied for this visit.
  }
}

// Until the visitor picks one, follow their system when it switches (e.g. at sunset).
export function followSystem() {
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (event) => {
    if (!saved()) apply(event.matches ? 'dark' : 'light');
  });
}
