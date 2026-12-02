import { useCallback, useMemo, useState, useRef, useEffect } from 'react';
import SpeechRecognition from './SpeechRecognition/SpeechRecognition';
import { AnswerText, PassagePopup, SourcesButton } from './CitedAnswer/CitedAnswer';
import config from '../config/config.js';
import { followUps, matchSuggestions } from '../suggestions.js';

function ChatBot({ messages, isWaiting, onSendMessage, onReplay }) {
  const [inputMessage, setInputMessage] = useState('');
  // Suggested questions while typing: open after a keystroke, closed once one is chosen,
  // the question is sent, or the box loses focus. highlight is the one the arrow keys are on.
  const [suggesting, setSuggesting] = useState(false);
  const [highlight, setHighlight] = useState(-1);
  const inputRef = useRef(null);
  const chatMessagesRef = useRef(null);
  const lastMessageRef = useRef(null);
  const speechRecognitionRef = useRef(null);
  // The one answer passage open under the conversation: { index, what } (CitedAnswer).
  const [openPassage, setOpenPassage] = useState(null);
  const closePassage = useCallback(() => setOpenPassage(null), []);
  const firstName = (config.PERSONA_DISPLAY_NAME || '').split(' ')[0];

  // Keep the newest message in view. A long answer is shown from its first line rather
  // than its last, so it reads from the top.
  useEffect(() => {
    const box = chatMessagesRef.current;
    if (!box) return;
    const bottom = box.scrollHeight - box.clientHeight;
    const last = messages[messages.length - 1];
    const isAnswer = !isWaiting && last && last.sender !== 'User' && last.sender !== 'System';
    box.scrollTop = isAnswer && lastMessageRef.current
      ? Math.min(lastMessageRef.current.offsetTop, bottom)
      : bottom;
  }, [messages, isWaiting]);

  const suggestions = useMemo(
    () => (suggesting ? matchSuggestions(inputMessage, config.SUGGESTED_QUESTIONS || []) : []),
    [inputMessage, suggesting],
  );
  const listOpen = suggestions.length > 0;
  const starters = config.STARTER_QUESTIONS || [];

  // After the newest answer: questions from the list about what it mentioned.
  const nextQuestions = useMemo(() => {
    const last = messages[messages.length - 1];
    if (isWaiting || messages.length < 2 || !last || last.sender === 'User' || last.sender === 'System') return [];
    const asked = messages.filter((m) => m.sender === 'User').map((m) => m.message);
    return followUps(`${asked[asked.length - 1] || ''} ${last.message}`, config.SUGGESTED_QUESTIONS || [], asked);
  }, [messages, isWaiting]);

  const choose = (question) => {
    setInputMessage(question);
    setSuggesting(false);
    setHighlight(-1);
    inputRef.current?.focus();
  };

  const sendMessage = () => {
    if (isWaiting || !inputMessage.trim()) return;
    onSendMessage(inputMessage.trim());
    setInputMessage('');
    setSuggesting(false);
    if (speechRecognitionRef.current) {
      speechRecognitionRef.current.stopListening();
    }
  };

  const handleKeyDown = (e) => {
    if (listOpen) {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        const last = suggestions.length - 1;
        setHighlight((current) => (e.key === 'ArrowDown'
          ? (current >= last ? 0 : current + 1)
          : (current <= 0 ? last : current - 1)));
        return;
      }
      if (e.key === 'Escape') {
        setSuggesting(false);
        return;
      }
      // Tab takes the highlighted suggestion (or the top one); Enter takes a highlighted one.
      if (e.key === 'Tab' || (e.key === 'Enter' && highlight >= 0)) {
        e.preventDefault();
        choose(suggestions[Math.max(highlight, 0)]);
        return;
      }
    }
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const handleTranscript = (transcript) => {
    setInputMessage(prev => {
      const space = prev ? ' ' : '';
      return prev + space + transcript;
    });
  };

  return (
    <div className="chatbot">
      <h6 className="mx-2">Chat</h6>
      <div className="chat-messages" ref={chatMessagesRef}>
        {messages.map((msg, index) => (
          <div
            key={index}
            className="message-container"
            ref={index === messages.length - 1 ? lastMessageRef : null}
          >
            {msg.sender === 'System' ? (
              // App notices (e.g. the answer service is down) are not the persona speaking.
              <div className="system-notice">
                {msg.message}
                {msg.retry && (
                  <button type="button" className="retry-button" disabled={isWaiting} onClick={() => onSendMessage(msg.retry, msg.retryFresh)}>
                    Try again
                  </button>
                )}
              </div>
            ) : (
              <>
                <div className="sender-label">{msg.sender === 'User' ? (msg.regenerated ? 'You · Asked again' : 'You') : msg.sender}</div>
                <div className={`message-bubble ${msg.sender === 'User' ? 'user-message' : 'persona-message'}`}>
                  {msg.sender === 'User' ? msg.message : (
                    <AnswerText
                      text={msg.message}
                      ownWords={msg.ownWords}
                      open={openPassage?.index === index ? openPassage.what : null}
                      onOpen={(what) => setOpenPassage(what == null ? null : { index, what })}
                    />
                  )}
                </div>
                {msg.sender !== 'User' && ((!config.HOSTED && msg.question) || (msg.videoUrl && onReplay) || msg.ownWords?.passages?.length > 0) && (
                  <div className="answer-actions">
                    {msg.videoUrl && onReplay && (
                      <button type="button" className="replay-button" onClick={() => onReplay(msg.videoUrl)}>
                        <i className="fas fa-rotate-right" aria-hidden="true"></i> Replay
                      </button>
                    )}
                    <SourcesButton
                      ownWords={msg.ownWords}
                      open={openPassage?.index === index ? openPassage.what : null}
                      onOpen={(what) => setOpenPassage(what == null ? null : { index, what })}
                    />
                    {!config.HOSTED && msg.question && (
                      <button type="button" className="replay-button" disabled={isWaiting} onClick={() => onSendMessage(msg.question, true)}>
                        Generate again
                      </button>
                    )}
                  </div>
                )}
                {openPassage?.index === index && (
                  <PassagePopup ownWords={msg.ownWords} open={openPassage.what} onClose={closePassage} />
                )}
                {msg.videoStatus === 'recording' && (
                  <div className="video-status" role="status">
                    <span className="video-status-dot" aria-hidden="true" />
                    <span className="video-status-body">
                      {msg.videoWaiting
                        ? `${firstName} is waiting to record this answer…`
                        : `${firstName} is recording this answer…`}
                      <span
                        className="video-progress"
                        role="progressbar"
                        aria-label="Video progress"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={Math.round((msg.videoProgress || 0) * 100)}
                      >
                        <span
                          className="video-progress-fill"
                          style={{ width: `${Math.round((msg.videoProgress || 0) * 100)}%` }}
                        />
                      </span>
                    </span>
                  </div>
                )}
                {msg.videoStatus === 'late' && (
                  <div className="video-status" role="status">
                    {firstName}'s video isn't ready yet. Ask again later to see it.
                  </div>
                )}
                {msg.videoStatus === 'busy' && (
                  <div className="video-status" role="status">
                    {firstName} is recording other answers right now, so this one is text only.
                  </div>
                )}
                {msg.videoStatus === 'declined' && (
                  <div className="video-status" role="status">This answer is text only.</div>
                )}
              </>
            )}
          </div>
        ))}
        {messages.length === 1 && !isWaiting && starters.length > 0 && (
          // Before the first question: a few that the interviews answer, ready to ask.
          <div className="starter-questions">
            <span className="starter-label">Try asking</span>
            {starters.map((question) => (
              <button key={question} type="button" className="starter-chip" onClick={() => onSendMessage(question)}>
                {question}
              </button>
            ))}
          </div>
        )}
        {nextQuestions.length > 0 && (
          <div className="starter-questions">
            <span className="starter-label">You might also ask</span>
            {nextQuestions.map((question) => (
              <button key={question} type="button" className="starter-chip" onClick={() => onSendMessage(question)}>
                {question}
              </button>
            ))}
          </div>
        )}
        {isWaiting && (
          <div className="message-container">
            <div className="sender-label">{config.PERSONA_DISPLAY_NAME}</div>
            <div className="message-bubble persona-message thinking" aria-label={`${firstName} is thinking`}>
              <span /><span /><span />
            </div>
          </div>
        )}
      </div>

      <div className="chat-input">
        {listOpen && (
          <ul id="question-suggestions" className="question-suggestions" role="listbox" aria-label="Suggested questions">
            {suggestions.map((question, index) => (
              <li
                key={question}
                id={`question-suggestion-${index}`}
                role="option"
                aria-selected={index === highlight}
                className={index === highlight ? 'active' : undefined}
                // mousedown, not click: the box would lose focus (and close the list) first.
                onMouseDown={(e) => { e.preventDefault(); choose(question); }}
              >
                {question}
              </li>
            ))}
          </ul>
        )}
        <input
          ref={inputRef}
          type="text"
          value={inputMessage}
          onChange={(e) => { setInputMessage(e.target.value); setSuggesting(true); setHighlight(-1); }}
          onKeyDown={handleKeyDown}
          onBlur={() => setSuggesting(false)}
          role="combobox"
          aria-autocomplete="list"
          aria-expanded={listOpen}
          aria-controls="question-suggestions"
          aria-activedescendant={listOpen && highlight >= 0 ? `question-suggestion-${highlight}` : undefined}
          autoComplete="off"
          className="form-control custom-form-css"
          placeholder={firstName ? `Ask ${firstName} a question…` : 'Ask a question…'}
          maxLength={config.MAX_QUESTION_CHARS || undefined}
        />
        <SpeechRecognition ref={speechRecognitionRef} onTranscript={handleTranscript} />
        <button onClick={sendMessage} className="btn btn-primary send-button" disabled={isWaiting}>
          <i className="fas fa-paper-plane"></i>
        </button>
      </div>
      {config.NOTICE && <p className="chat-notice">{config.NOTICE}</p>}
    </div>
  );
}

export default ChatBot;
