import { Fragment, useEffect, useRef, useState } from 'react';
import { excerpt, passageTitle, piecesAtMarks, wholePassage } from '../../ownWords.js';
import './CitedAnswer.css';

// An answer's interview passages, from the Service's own_words (ownWords.js). In the
// answer, a small number follows each run of the persona's own words; under it, a Sources
// button lists every passage behind the answer. Either opens a popup under the answer (from
// the bottom of the screen on a phone). `open` is what's showing: a passage number,
// 'sources', or null; the parent keeps it, so only one is open at a time.

export function AnswerText({ text, ownWords, open, onOpen }) {
  return piecesAtMarks(text, ownWords?.marks).map((piece, index) => (
    <Fragment key={index}>
      {piece.text}
      {piece.ref && (
        <sup>
          <button
            type="button"
            className="ref-number"
            aria-expanded={open === piece.ref}
            aria-label={`Passage ${piece.ref}: where these words come from`}
            onClick={() => onOpen(open === piece.ref ? null : piece.ref)}
          >
            {piece.ref}
          </button>
        </sup>
      )}
    </Fragment>
  ));
}

export function SourcesButton({ ownWords, open, onOpen }) {
  if (!ownWords?.passages?.length) return null;
  return (
    <button
      type="button"
      className="sources-button"
      aria-expanded={open === 'sources'}
      onClick={() => onOpen(open === 'sources' ? null : 'sources')}
    >
      Sources
    </button>
  );
}

function PassageText({ passage, whole, around }) {
  const shown = whole
    ? { parts: wholePassage(passage), cutBefore: false, cutAfter: false }
    : excerpt(passage, around);
  return (
    <p className="passage-text">
      {shown.cutBefore && '…'}
      {shown.parts.map((part, index) => (part.repeated
        ? <u key={index}>{part.text}</u>
        : <Fragment key={index}>{part.text}</Fragment>))}
      {shown.cutAfter && '…'}
    </p>
  );
}

const SHORT_LIST = 3;

export function PassagePopup({ ownWords, open, onClose }) {
  const box = useRef(null);
  const [whole, setWhole] = useState(false);
  const [everyPassage, setEveryPassage] = useState(false);
  useEffect(() => {
    setWhole(false);
    setEveryPassage(false);
    // Under the newest answer it can open below the bottom of the conversation.
    if (open != null) box.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [open]);

  // Escape, or a tap anywhere else, closes it. Numbers and Sources buttons open their own.
  useEffect(() => {
    if (open == null) return undefined;
    const onKey = (event) => event.key === 'Escape' && onClose();
    const onDown = (event) => {
      if (box.current?.contains(event.target) || event.target.closest?.('.ref-number, .sources-button')) return;
      onClose();
    };
    document.addEventListener('keydown', onKey);
    document.addEventListener('mousedown', onDown);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('mousedown', onDown);
    };
  }, [open, onClose]);

  const passages = ownWords?.passages || [];
  if (open == null || !passages.length) return null;

  if (open === 'sources') {
    const shown = everyPassage ? passages : passages.slice(0, SHORT_LIST);
    return (
      <div className="passage-popup" ref={box} role="dialog" aria-label="Where this answer comes from">
        <div className="passage-popup-head">
          <span>Where this answer comes from</span>
          <button type="button" className="passage-close" aria-label="Close" onClick={onClose}>✕</button>
        </div>
        <div className="passage-scroll">
          {shown.map((passage, index) => (
            <div key={index} className="passage-item">
              <PassageText passage={passage} around={140} />
              <cite>{passage.ref ? `${passage.ref} · ` : ''}{passage.source}</cite>
            </div>
          ))}
        </div>
        {passages.length > SHORT_LIST && (
          <button type="button" className="passage-more" onClick={() => setEveryPassage((all) => !all)}>
            {everyPassage ? 'Show fewer' : `All ${passages.length} passages behind this answer`}
          </button>
        )}
      </div>
    );
  }

  const passage = passages.find((p) => p.ref === open);
  if (!passage) return null;
  const cut = excerpt(passage);
  return (
    <div className="passage-popup" ref={box} role="dialog" aria-label={`Passage ${open}`}>
      <div className="passage-popup-head">
        <span>{open} · {passageTitle(passage.source)}</span>
        <button type="button" className="passage-close" aria-label="Close" onClick={onClose}>✕</button>
      </div>
      <div className="passage-scroll">
        <PassageText passage={passage} whole={whole} />
      </div>
      <cite>{passage.source}</cite>
      {(cut.cutBefore || cut.cutAfter) && (
        <button type="button" className="passage-more" onClick={() => setWhole((w) => !w)}>
          {whole ? 'Show less' : 'Show the whole passage'}
        </button>
      )}
    </div>
  );
}
