import React, { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import { BrowserRouter as Router, Routes, Route, useLocation } from 'react-router-dom';
import ChatBot from './components/ChatBot';
import VideoPlayer from './components/VideoPlayer';
import './App.css';
import Navbar from './components/Navbar/Navbar';
import ContextPanel from './components/ContextPanel/ContextPanel';
import Footer from './components/Footer/Footer';
import Gallery from './components/Gallery/Gallery';
// The About page and its map load only when someone opens it.
const About = lazy(() => import('./components/About/About'));
import axios from 'axios';
import config from './config/config.js';
import { loadGallery, newEntry, saveGallery, updateByJob } from './gallery.js';
import { loadConversation, saveConversation } from './conversation.js';
import { forGallery } from './ownWords.js';

// A new answer's video is made in the background, which takes minutes. The page asks the
// Service every few seconds whether it is ready, and gives up after the limit (the job
// may have failed) so the "recording" line does not spin forever.
const VIDEO_POLL_MS = 5000;
const VIDEO_WAIT_LIMIT_MS = 10 * 60 * 1000;

// The tab's session storage, or null where the browser refuses it (some private modes).
const sessionStore = (() => {
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
})();

// An address on the answer service. Hosted, SERVICE_URL is "/api/" on the page's own
// server, so it is read relative to the page first.
const serviceUrl = (path) => new URL(path, new URL(config.SERVICE_URL, window.location.href)).toString();

// Fills the window: the persona and where the answers come from on the left, the
// conversation on the right with the question box always in view. Phones stack them.
function MainContent({ messages, images, isTalking, isWaiting, videoSrc, playbackId, onTalkingComplete, handleSendMessage, onReplay }) {
  return (
    <div className="stage-layout">
      <div className="stage">
        <VideoPlayer
          isTalking={isTalking}
          videoSrc={videoSrc}
          playbackId={playbackId}
          onTalkingComplete={onTalkingComplete}
        />
        <ContextPanel images={images} />
      </div>
      <ChatBot messages={messages} isWaiting={isWaiting} onSendMessage={handleSendMessage} onReplay={onReplay} />
    </div>
  );
}

const greeting = () => ({
  sender: config.PERSONA_DISPLAY_NAME,
  message: config.LANGUAGE === 'el'
    ? `Γεια σας, είμαι ${config.PERSONA_DISPLAY_NAME}. Ρωτήστε με για τη ζωή μου.`
    : `Hello, I'm ${config.PERSONA_DISPLAY_NAME}. Ask me anything about my life.`,
});

function AppContent() {
  // The conversation survives a refresh (conversation.js), with any video still recording.
  const [saved] = useState(() => loadConversation(sessionStore, config.PERSONA, greeting()));
  const [messages, setMessages] = useState(saved.messages);
  const [isTalking, setIsTalking] = useState(false);
  const [videoSrc, setVideoSrc] = useState(null);
  const [playbackId, setPlaybackId] = useState(0);
  const [images, setImages] = useState([]);
  const [isWaiting, setIsWaiting] = useState(false);
  const requestInProgress = useRef(false);
  // The newest answer whose video is still being made: { uuid, startedAt }.
  const [pendingVideo, setPendingVideo] = useState(saved.pendingVideo);
  useEffect(() => { saveConversation(sessionStore, config.PERSONA, { messages, pendingVideo }); }, [messages, pendingVideo]);
  // Every answer this visit, for the gallery (gallery.js).
  const [history, setHistory] = useState(() => loadGallery(sessionStore, config.PERSONA));
  useEffect(() => { saveGallery(sessionStore, config.PERSONA, history); }, [history]);
  const location = useLocation();
  const isAboutPage = location.pathname === '/about';

  // Stable, so the video player's effect does not rerun (and restart its videos) every
  // time the page re-renders, e.g. on each progress update.
  const handleTalkingComplete = useCallback(() => setIsTalking(false), []);

  // Each playback request starts over, including when a cached answer returns the same URL.
  const handleReplay = useCallback((url) => {
    setVideoSrc(url);
    setPlaybackId(id => id + 1);
    setIsTalking(true);
  }, []);

  const updateVideoMessage = (uuid, changes) => {
    setMessages(prev => prev.map(msg => (msg.videoJob === uuid ? { ...msg, ...changes } : msg)));
  };

  useEffect(() => {
    if (!pendingVideo) return undefined;
    let cancelled = false;
    let timer;
    const check = async () => {
      if (Date.now() - pendingVideo.startedAt > VIDEO_WAIT_LIMIT_MS) {
        updateVideoMessage(pendingVideo.uuid, { videoStatus: 'late' });
        setPendingVideo(null);
        return;
      }
      try {
        const { data } = await axios.get(serviceUrl('/api/video_status/'), {
          params: { persona: config.PERSONA, job_uuid: pendingVideo.uuid },
        });
        if (cancelled) return;
        if (!data.ready) {
          // Generation no longer has the job (it failed or was dropped): stop waiting.
          if (data.gone) {
            updateVideoMessage(pendingVideo.uuid, { videoStatus: 'late' });
            setHistory(prev => updateByJob(prev, pendingVideo.uuid, { videoStatus: 'late' }));
            setPendingVideo(null);
          } else if (typeof data.progress === 'number') {
            updateVideoMessage(pendingVideo.uuid, { videoProgress: data.progress, videoWaiting: Boolean(data.waiting) });
          }
          return;
        }
        const videoUrl = serviceUrl(data.video_url);
        updateVideoMessage(pendingVideo.uuid, { videoStatus: null, videoUrl });
        setHistory(prev => updateByJob(prev, pendingVideo.uuid, { videoUrl, videoStatus: null }));
        setPendingVideo(null);
        handleReplay(videoUrl);
      } catch (error) {
        // The Service may be restarting; the next check tries again.
        console.error('Error checking on the answer video:', error);
      }
    };
    const poll = async () => {
      await check();
      if (!cancelled) timer = setTimeout(poll, VIDEO_POLL_MS);
    };
    poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [handleReplay, pendingVideo]);

  const handleSendMessage = async (message, forceFresh = false) => {
    if (requestInProgress.current) return;
    requestInProgress.current = true;
    // A new question moves on from the previous answer: its video, if still being made,
    // must not start playing over the new one.
    if (pendingVideo) {
      updateVideoMessage(pendingVideo.uuid, { videoStatus: null });
      setPendingVideo(null);
    }
    // Add user message
    setMessages(prev => [...prev, { sender: 'User', message, regenerated: forceFresh }]);
    setImages([]);
    setIsWaiting(true);

    try {
      // Make API call to get response from the backend
      const response = await axios.post(config.SERVICE_URL_CHAT, {
        persona: config.PERSONA,
        collection_docs:'1',
        collection_gallery:'1',
        collection_service:'1',
        question: message,
        ...(forceFresh ? { force_fresh: true } : {}),
      });

      // Extract the response from the API
      const chatResponse = response.data.message;
      if (!chatResponse) throw new Error('The answer service sent an empty answer.');

      // Add Persona's response from the API. Only play a video made for this answer: until
      // one exists the Service sends a stand-in clip of the real person, which would put
      // unrelated words in their mouth, so they keep listening instead.
      const hasVideo = Boolean(response.data.service_match_found && response.data.video_url);
      const videoUrl = hasVideo ? serviceUrl(response.data.video_url) : null;
      // No video yet means the Service sent the answer off to be recorded; watch for it.
      const videoJob = !hasVideo && response.data.generation_pending && response.data.job_uuid ? response.data.job_uuid : null;
      setMessages(prev => [...prev, {
        sender: config.PERSONA_DISPLAY_NAME,
        message: chatResponse,
        question: message,
        videoJob,
        // Hosted runs say why a new answer isn't being recorded: 'busy' or 'declined'.
        videoStatus: videoJob ? 'recording' : (response.data.video_skipped || null),
        videoProgress: 0,
        // For the answer's replay button.
        videoUrl,
        // Its reference numbers and Sources (components/CitedAnswer).
        ownWords: response.data.own_words || null,
      }]);
      if (videoJob) {
        setPendingVideo({ uuid: videoJob, startedAt: Date.now() });
      }
      const matches = Array.isArray(response.data.matches) ? response.data.matches : [];
      const photos = matches.map((match) => ({
        ...match,
        src: Array.isArray(match.image) ? match.image[0] : match.image,
      })).filter(({ src }) => typeof src === 'string' && src);
      setImages(photos);
      setHistory(prev => [...prev, newEntry({
        question: message,
        answer: chatResponse,
        photo: photos[0] ? { src: photos[0].src, caption: photos[0].caption || '', source: photos[0].source || '' } : null,
        sources: Array.isArray(response.data.sources) ? response.data.sources.slice(0, 3) : [],
        ownWords: forGallery(response.data.own_words),
        videoUrl,
        videoStatus: videoJob ? 'recording' : (response.data.video_skipped || null),
        jobUuid: videoJob,
      })]);
      if (videoUrl) handleReplay(videoUrl);
      else setIsTalking(false);
    } catch (error) {
      console.error('Error getting response from API:', error);
      // Shown as a notice from the app, not as words from the persona.
      const detail = error.response?.data?.detail;
      // Worth trying again: the service couldn't be reached or failed. Not: a limit, or a
      // question that was too long.
      const retryable = !error.response || error.response.status >= 500;
      setMessages(prev => [...prev, {
        sender: 'System',
        retry: retryable ? message : undefined,
        retryFresh: forceFresh,
        // Hosted, the server's messages are already written for visitors.
        message: detail
          ? (config.HOSTED ? detail : `Hibiki couldn't answer that: ${detail}`)
          : config.HOSTED
            ? "Hibiki isn't available right now. Please try again later."
            : "Couldn't reach Hibiki's answer service. Make sure it's running, then try again.",
      }]);
      setIsTalking(false);
    } finally {
      requestInProgress.current = false;
      setIsWaiting(false);
    }
  };

  return (
    <div className="app-container">
      {!isAboutPage && <Navbar galleryCount={history.length} />}
      <main className="main-content">
        <Routes>
          <Route path="/" element={
            <MainContent
              messages={messages}
              images={images}
              isTalking={isTalking}
              isWaiting={isWaiting}
              videoSrc={videoSrc}
              playbackId={playbackId}
              onTalkingComplete={handleTalkingComplete}
              handleSendMessage={handleSendMessage}
              onReplay={handleReplay}
            />
          } />
          <Route path="/gallery" element={<Gallery history={history} />} />
          <Route path="/about" element={<Suspense fallback={null}><About /></Suspense>} />
        </Routes>
      </main>
      {!isAboutPage && <Footer />}
    </div>
  );
}

function App() {
  return (
    <Router>
      <AppContent />
    </Router>
  );
}

export default App;
