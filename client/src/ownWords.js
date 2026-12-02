// The persona's own words in an answer (the Service's own_words, service/core/own_words.py):
// where each small reference number goes in the answer, and the passages they open.

// The answer cut at each number: [{ text, ref }], ref null for the last piece.
export function piecesAtMarks(text, marks = []) {
  const pieces = [];
  let from = 0;
  for (const { at, ref } of [...marks].sort((a, b) => a.at - b.at)) {
    if (at < from || at > text.length) continue;
    pieces.push({ text: text.slice(from, at), ref });
    from = at;
  }
  pieces.push({ text: text.slice(from), ref: null });
  return pieces;
}

// Part of a passage to show: around the words the answer repeats (or its start when there
// are none), cut at spaces. [{ text, repeated }], with whether text was cut before and after.
export function excerpt(passage, around = 240) {
  const { text } = passage;
  const words = passage.words || [];
  let start = words.length ? Math.max(0, words[0][0] - around) : 0;
  let end = words.length ? Math.min(text.length, words[words.length - 1][1] + around) : Math.min(text.length, 2 * around);
  if (start > 0) start = text.indexOf(' ', start) + 1 || start;
  if (end < text.length) end = text.lastIndexOf(' ', end) > start ? text.lastIndexOf(' ', end) : end;
  return { parts: marked(text, words, start, end), cutBefore: start > 0, cutAfter: end < text.length };
}

// The whole passage, split the same way.
export function wholePassage(passage) {
  return marked(passage.text, passage.words || [], 0, passage.text.length);
}

function marked(text, words, start, end) {
  const parts = [];
  let at = start;
  for (const [a, b] of words) {
    const from = Math.max(a, at);
    const to = Math.min(b, end);
    if (to <= from) continue;
    if (from > at) parts.push({ text: text.slice(at, from), repeated: false });
    parts.push({ text: text.slice(from, to), repeated: true });
    at = to;
  }
  if (at < end) parts.push({ text: text.slice(at, end), repeated: false });
  return parts;
}

export function passageTitle({ source = '', title, page } = {}) {
  const label = title || source.match(/«([^»]+)»/)?.[1] || 'Source passage';
  const locator = page || source.match(/(?:σελ\.|σ\.)\s*(?:PDF\s+)?\d+(?:[–-]\d+)?/u)?.[0];
  return locator ? `${label} · ${locator}` : label;
}

// What the gallery keeps (it lives in the tab's small session storage): the numbered
// passages and the first few of the rest.
export function forGallery(ownWords, keep = 3) {
  if (!ownWords || !Array.isArray(ownWords.passages)) return null;
  return { ...ownWords, passages: ownWords.passages.filter((p, index) => p.ref || index < keep) };
}
