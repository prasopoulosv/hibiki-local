import ShowImage from '../ShowImage/ShowImage';
import config from '../../config/config.js';
import './ContextPanel.css';

// The panel under the video. It says who the persona is and which interviews every answer
// comes from, until an answer brings archival photos. The interview passages behind an
// answer open from the answer itself (components/CitedAnswer).
function ContextPanel({ images }) {
  const name = config.PERSONA_DISPLAY_NAME;
  const photoCredits = images.map(({ source }) => source).filter(Boolean);

  return (
    <aside className="context-panel" aria-label="Where the answers come from">
      {images.length > 0 ? (
        <div className="context-photos">
          <ShowImage images={images} />
          {photoCredits.map((credit, index) => (
            <p key={`photo-${index}`} className="context-credit">Photo: {credit}</p>
          ))}
        </div>
      ) : (
        <>
          <h6 className="context-heading">About {name}</h6>
          {config.ABOUT && <p className="context-about">{config.ABOUT}</p>}
          <p className="context-note">
            Every answer comes only from {name}'s {config.SOURCES.length ? 'interviews below' : 'oral history interviews'}.
            A small number in an answer opens the passage those words come from, and Sources lists them all.
          </p>
          {config.SOURCES.length > 0 && (
            <ul className="context-sources">
              {config.SOURCES.map((source, index) => <li key={index}>{source}</li>)}
            </ul>
          )}
        </>
      )}
    </aside>
  );
}

export default ContextPanel;
