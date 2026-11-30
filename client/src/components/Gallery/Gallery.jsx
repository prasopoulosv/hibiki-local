import { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import config from '../../config/config.js';
import { AnswerText, PassagePopup, SourcesButton } from '../CitedAnswer/CitedAnswer';
import './Gallery.css';

// Every question asked in this browser tab, as polaroids: the answer's archival photo
// (or the persona's portrait) with the question written underneath. Opening one shows
// the video, the whole answer and the photo.
function Gallery({ history }) {
  const [openId, setOpenId] = useState(null);
  // The open entry's passage: a number, 'sources' or null (components/CitedAnswer).
  const [passage, setPassage] = useState(null);
  const closePassage = useCallback(() => setPassage(null), []);
  const navigate = useNavigate();
  const name = config.PERSONA_DISPLAY_NAME || '';
  const firstName = name.split(' ')[0];
  // Looked up on each render, so a video that finishes while the entry is open appears.
  const open = history.find((entry) => entry.id === openId);

  useEffect(() => setPassage(null), [openId]);

  useEffect(() => {
    const close = (event) => event.key === 'Escape' && setOpenId(null);
    document.addEventListener('keydown', close);
    return () => document.removeEventListener('keydown', close);
  }, []);

  return (
    <div className="gallery-page">
      <div className="gallery-header">
        <div>
          <h2>Your questions</h2>
          <p>
            {history.length
              ? `${history.length} ${history.length === 1 ? 'question' : 'questions'} for ${name} this visit`
              : `Everything you ask ${firstName} this visit collects here.`}
          </p>
        </div>
        <button type="button" className="gallery-back" onClick={() => navigate('/')}>Back to chat</button>
      </div>

      {history.length === 0 ? (
        <div className="gallery-empty">
          <p>Nothing here yet. Ask {firstName} a question, and it will appear here with the answer, photos and video.</p>
          <button type="button" className="gallery-back" onClick={() => navigate('/')}>Ask a question</button>
        </div>
      ) : (
        <ul className="gallery-grid">
          {[...history].reverse().map((entry, index) => (
            <li key={entry.id} style={{ '--tilt': `${[-1.6, 1.1, -0.6, 1.8, -1.2, 0.7][index % 6]}deg` }}>
              <button type="button" className="polaroid" onClick={() => setOpenId(entry.id)}>
                <span className="polaroid-picture">
                  {entry.photo?.src || config.PORTRAIT
                    ? <img src={entry.photo?.src || config.PORTRAIT} alt="" className={entry.photo?.src ? '' : 'portrait'} />
                    : <span className="polaroid-quote" aria-hidden="true">“</span>}
                  {entry.videoUrl && <span className="polaroid-play" aria-label="Has a video">▶</span>}
                  {entry.videoStatus === 'recording' && <span className="polaroid-badge">Recording…</span>}
                </span>
                <span className="polaroid-caption">{entry.question}</span>
                <span className="polaroid-answer">{entry.answer}</span>
              </button>
            </li>
          ))}
        </ul>
      )}

      {open && (
        <div className="gallery-lightbox" role="dialog" aria-modal="true" aria-label={open.question} onClick={() => setOpenId(null)}>
          <div className="lightbox-card" onClick={(event) => event.stopPropagation()}>
            <button type="button" className="lightbox-close" onClick={() => setOpenId(null)} aria-label="Close">×</button>
            {open.videoUrl
              ? <video key={open.videoUrl} src={open.videoUrl} controls autoPlay playsInline className="lightbox-video" />
              : open.photo?.src && <img src={open.photo.src} alt={open.photo.caption || ''} className="lightbox-video" />}
            <p className="lightbox-question">{open.question}</p>
            <p className="lightbox-answer">
              <AnswerText text={open.answer} ownWords={open.ownWords} open={passage} onOpen={setPassage} />
            </p>
            <div className="answer-actions">
              <SourcesButton ownWords={open.ownWords} open={passage} onOpen={setPassage} />
            </div>
            <PassagePopup ownWords={open.ownWords} open={passage} onClose={closePassage} />
            {open.videoStatus === 'recording' && <p className="lightbox-note">{firstName} is still recording this answer…</p>}
            {open.photo?.src && (
              <figure className="lightbox-figure">
                {open.videoUrl && <img src={open.photo.src} alt="" />}
                <figcaption>{[open.photo.caption, open.photo.source].filter(Boolean).join(' · ')}</figcaption>
              </figure>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default Gallery;
