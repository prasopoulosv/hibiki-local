// The visitor's gallery: every question asked in this browser tab, with the answer,
// its photo and its video. It lives in the tab's sessionStorage, so a refresh keeps it,
// closing the tab clears it, and nothing leaves the browser.

let made = 0;

export function newEntry({ question, answer, photo = null, sources = [], ownWords = null, videoUrl = null, videoStatus = null, jobUuid = null }) {
  made += 1;
  return { id: `${Date.now()}-${made}`, question, answer, photo, sources, ownWords, videoUrl, videoStatus, jobUuid, askedAt: Date.now() };
}

// A video recorded after its answer arrived: fill it in on the entry it belongs to.
export function updateByJob(history, jobUuid, changes) {
  return history.map((entry) => (jobUuid && entry.jobUuid === jobUuid ? { ...entry, ...changes } : entry));
}

const key = (persona) => `hibiki-gallery:${persona}`;

export function loadGallery(storage, persona) {
  try {
    const saved = JSON.parse(storage.getItem(key(persona)) || '[]');
    return Array.isArray(saved) ? saved.filter((entry) => entry && typeof entry.question === 'string') : [];
  } catch {
    return [];
  }
}

// Photos arrive as image data, and session storage is small: when they don't fit, keep
// the questions and answers without them.
export function saveGallery(storage, persona, history) {
  if (!storage) return false;
  for (const entries of [history, history.map((entry) => ({ ...entry, photo: null }))]) {
    try {
      storage.setItem(key(persona), JSON.stringify(entries));
      return true;
    } catch {
      // Too big for what's left of the storage; try again without photos.
    }
  }
  return false;
}
