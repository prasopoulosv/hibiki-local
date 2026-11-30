// Questions to offer while a visitor types (the persona's visitor_questions.json).
// Every meaningful word typed must start a word of the question, in any order; the
// word still being typed can be unfinished. Small words ("how", "did", "you") don't
// have to match, unless nothing else has been typed: then the question must start
// with them.

const SMALL_WORDS = new Set(('a an and are be can could did do does for had has have how i in is it me my ' +
  'of on or tell that the this to was were what when where which who why will with would you your about').split(' '));

const words = (text) => text.toLowerCase().replace(/[^a-z0-9']+/g, ' ').trim().split(' ').filter(Boolean);

export function matchSuggestions(text, questions, limit = 5) {
  const typed = words(text);
  if (text.trim().length < 2 || !typed.length) return [];
  const meaningful = typed.filter((word) => !SMALL_WORDS.has(word));
  const typedLine = typed.join(' ');
  const scored = [];
  for (const question of questions) {
    const own = words(question);
    const line = own.join(' ');
    if (line === typedLine) continue; // already typed in full
    const startsTheSame = line.startsWith(typedLine);
    let matches;
    if (meaningful.length) {
      matches = meaningful.every((word, i) => {
        const last = typed[typed.length - 1] === word && i === meaningful.length - 1;
        return own.some((other) => (last ? other.startsWith(word) : other === word || other.startsWith(word)));
      });
    } else {
      matches = startsTheSame;
    }
    if (matches) scored.push({ question, score: (startsTheSame ? 10 : 0) - own.length / 100 });
  }
  return scored.sort((a, b) => b.score - a.score).slice(0, limit).map(({ question }) => question);
}

// "You might also ask": questions from the list that share words with an answer (and
// its question), most in common first, leaving out ones already asked. Words are
// compared by their first five letters, so "farm" and "farming" or "Minnesota" and
// "Minnesota's" count as the same.
const stems = (text) => new Set(words(text)
  .filter((word) => word.length >= 4 && !SMALL_WORDS.has(word))
  .map((word) => word.slice(0, 5)));

export function followUps(text, questions, asked = [], limit = 3) {
  const said = stems(text);
  const done = new Set(asked.map((question) => words(question).join(' ')));
  return questions
    .filter((question) => !done.has(words(question).join(' ')))
    .map((question, order) => ({ question, order, shared: [...stems(question)].filter((s) => said.has(s)).length }))
    .filter(({ shared }) => shared > 0)
    .sort((a, b) => b.shared - a.shared || a.order - b.order)
    .slice(0, limit)
    .map(({ question }) => question);
}
