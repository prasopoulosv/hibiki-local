import { useEffect, useRef, useState } from 'react';
import config from '../config/config.js';

const SOUND_KEY = 'hibiki-sound';

function savedSound() {
  try {
    const saved = JSON.parse(localStorage.getItem(SOUND_KEY) || 'null');
    if (saved && typeof saved.volume === 'number') {
      return { volume: Math.min(1, Math.max(0, saved.volume)), muted: Boolean(saved.muted) };
    }
  } catch {
    // Unreadable or refused: the usual volume.
  }
  return { volume: 0.7, muted: false };
}

function VideoPlayer({ isTalking, videoSrc, onTalkingComplete }) {
  // Refs for video elements and controls
  const listeningVideoRef = useRef(null);
  const talkingVideoRef = useRef(null);
  const volumeControlRef = useRef(null);
  const volumeTrackRef = useRef(null);

  // State management. Volume and mute are remembered in this browser between visits.
  const [volume, setVolume] = useState(() => savedSound().volume);
  const [isHovered, setIsHovered] = useState(false);
  const [isMuted, setIsMuted] = useState(() => savedSound().muted);
  const [isDragging, setIsDragging] = useState(false);
  // The browser wouldn't start the answer with sound (phones, mostly): it plays silently
  // and offers a tap for sound.
  const [needsTap, setNeedsTap] = useState(false);
  const mutedRef = useRef(isMuted);
  const firstName = (config.PERSONA_DISPLAY_NAME || '').split(' ')[0];

  useEffect(() => {
    mutedRef.current = isMuted;
    try {
      localStorage.setItem(SOUND_KEY, JSON.stringify({ volume, muted: isMuted }));
    } catch {
      // Not remembered; the setting still holds for this visit.
    }
    const talking = talkingVideoRef.current;
    if (talking) {
      talking.volume = volume;
      talking.muted = isMuted;
    }
  }, [volume, isMuted]);

  // Start the answer; if the browser refuses sound without a tap, start it silently.
  const playAnswer = (video) => video.play().catch((error) => {
    if (error?.name !== 'NotAllowedError') {
      console.error(error);
      return;
    }
    video.muted = true;
    video.play().then(() => setNeedsTap(true)).catch(console.error);
  });

  const tapForSound = () => {
    const talking = talkingVideoRef.current;
    if (!talking) return;
    setNeedsTap(false);
    if (isMuted || volume === 0) updateVolume(0.7);
    talking.muted = false;
    talking.currentTime = 0;
    talking.play().catch(console.error);
  };

  // Update volume with immediate effect
  const updateVolume = (newVolume) => {
    const clampedVolume = Math.min(1, Math.max(0, newVolume));

    // Update state
    setVolume(clampedVolume);
    setIsMuted(clampedVolume === 0);

    // Only the talking video carries response audio. The listening loop stays silent.
    if (talkingVideoRef.current) {
      talkingVideoRef.current.volume = clampedVolume;
      talkingVideoRef.current.muted = clampedVolume === 0;
    }
  };

  // Handle slider input changes
  const handleVolumeChange = (e) => {
    updateVolume(parseFloat(e.target.value));
  };

  // Handle direct track clicks
  const handleTrackClick = (e) => {
    if (!volumeTrackRef.current) return;

    const trackRect = volumeTrackRef.current.getBoundingClientRect();
    const clickPosition = trackRect.bottom - e.clientY;
    const newVolume = Math.min(1, Math.max(0, clickPosition / trackRect.height));

    // Immediate update without state delay
    setVolume(newVolume);
    const slider = volumeTrackRef.current.querySelector('input');
    if (slider) slider.value = newVolume;

    // Keep the listening loop silent while updating response volume.
    if (talkingVideoRef.current) {
      talkingVideoRef.current.volume = newVolume;
      talkingVideoRef.current.muted = newVolume === 0;
    }

    // Sync mute state
    setIsMuted(newVolume === 0);
  };

  // Toggle mute with immediate feedback
  const toggleMute = () => {
    if (isMuted) {
      // Unmute and restore volume
      updateVolume(volume > 0 ? volume : 0.7);
    } else {
      // Mute by setting volume to 0
      updateVolume(0);
    }
  };

  // Touch event handlers
  const handleTouchStart = () => {
    setIsHovered(true);
    setIsDragging(true);
  };

  const handleTouchEnd = () => {
    if (!isDragging) setIsHovered(false);
  };

  // Close volume control when clicking outside
  useEffect(() => {
    const handleClickOutside = (e) => {
      if (volumeControlRef.current && !volumeControlRef.current.contains(e.target)) {
        setIsHovered(false);
        setIsDragging(false);
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('touchstart', handleClickOutside);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('touchstart', handleClickOutside);
    };
  }, []);

  // Preload talking video
  useEffect(() => {
    if (talkingVideoRef.current) {
      talkingVideoRef.current.preload = 'auto';
    }
  }, []);

  // Set up listening video loop
  useEffect(() => {
    const listeningVideo = listeningVideoRef.current;
    if (!listeningVideo) return;

    const playVideo = () => {
      listeningVideo.play().catch(e => console.error('Playback failed:', e));
    };

    playVideo();
    listeningVideo.onended = playVideo;

    return () => {
      listeningVideo.pause();
      listeningVideo.onended = null;
    };
  }, []);

  // Handle talking/listening transitions
  useEffect(() => {
    const listeningVideo = listeningVideoRef.current;
    const talkingVideo = talkingVideoRef.current;
    if (!talkingVideo) return;
    if (!listeningVideo) {
      if (isTalking && videoSrc) {
        talkingVideo.style.display = 'block';
        talkingVideo.style.opacity = '1';
        playAnswer(talkingVideo);
        talkingVideo.onended = () => {
          setNeedsTap(false);
          talkingVideo.muted = mutedRef.current;
          onTalkingComplete();
        };
      } else {
        talkingVideo.pause();
        setNeedsTap(false);
      }
      return () => { talkingVideo.onended = null; talkingVideo.pause(); };
    }

    let cancelled = false;
    let animationFrame;

    const playTalking = () => {
      if (!cancelled) playAnswer(talkingVideo);
    };

    if (isTalking) {
      listeningVideo.pause();
      listeningVideo.currentTime = 0;
      talkingVideo.pause();
      talkingVideo.currentTime = 0;
      talkingVideo.style.display = 'block';
      talkingVideo.style.opacity = '0';
      talkingVideo.load();
      talkingVideo.addEventListener('canplay', playTalking, { once: true });

      animationFrame = requestAnimationFrame(() => {
        if (cancelled) return;
        talkingVideo.style.opacity = '1';
        if (talkingVideo.readyState >= 3) playTalking();
      });

      talkingVideo.onended = () => {
        if (cancelled) return;
        setNeedsTap(false);
        talkingVideo.muted = mutedRef.current;
        talkingVideo.style.opacity = '0';
        talkingVideo.style.display = 'none';
        listeningVideo.currentTime = 0;
        listeningVideo.style.opacity = '1';
        listeningVideo.play().catch(console.error);
        onTalkingComplete();
      };
    } else {
      talkingVideo.pause();
      setNeedsTap(false);
      talkingVideo.muted = mutedRef.current;
      talkingVideo.style.opacity = '0';
      talkingVideo.style.display = 'none';
      listeningVideo.currentTime = 0;
      listeningVideo.style.opacity = '1';
      listeningVideo.play().catch(console.error);
    }

    return () => {
      cancelled = true;
      if (animationFrame) cancelAnimationFrame(animationFrame);
      talkingVideo.removeEventListener('canplay', playTalking);
      talkingVideo.onended = null;
    };
  }, [isTalking, onTalkingComplete, videoSrc]);

  return (
    <div className="video-player">
      <div className="video-container">
        {/* Listening Video (looped) */}
        {config.LISTENING_VIDEO ? <video
          ref={listeningVideoRef}
          loop
          muted
          autoPlay
          playsInline
          src={config.LISTENING_VIDEO}
        /> : (
          // Text-only persona: their portrait (or their name) fills the frame instead of black.
          <div className="persona-card" role="img" aria-label={`${config.PERSONA_DISPLAY_NAME}, text chat`}>
            {config.PORTRAIT
              ? <img src={config.PORTRAIT} alt="" />
              : <span className="persona-card-name">{config.PERSONA_DISPLAY_NAME}</span>}
            <span className="persona-card-mode">Text chat</span>
          </div>
        )}

        {/* Talking Video (triggered) */}
        <video
          ref={talkingVideoRef}
          style={{ display: 'none' }}
          preload="auto"
          playsInline
          src={videoSrc || config.TALKING_VIDEO || undefined}
        />

        {needsTap && (
          <button type="button" className="tap-for-sound" onClick={tapForSound}>
            <i className="fas fa-volume-high" aria-hidden="true"></i> Tap to hear {firstName || 'the answer'}
          </button>
        )}

        {/* Volume Control */}
        <div
          ref={volumeControlRef}
          className="volume-control"
          style={{ display: videoSrc ? undefined : 'none' }}
          onMouseEnter={() => setIsHovered(true)}
          onMouseLeave={() => !isDragging && setIsHovered(false)}
          onTouchStart={handleTouchStart}
          onTouchEnd={handleTouchEnd}
        >
          <div className={`volume-slider-container ${isHovered ? 'expanded' : ''}`}>
            <div
              ref={volumeTrackRef}
              className="volume-track"
              onClick={handleTrackClick}
              role="slider"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={volume * 100}
              aria-label="Volume control"
            >
              <div
                className="volume-fill"
                style={{
                  height: `${isMuted ? 0 : volume * 100}%`,
                  transition: isDragging ? 'none' : 'height 0.05s linear'
                }}
              />
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={isMuted ? 0 : volume}
                onChange={handleVolumeChange}
                onMouseDown={() => setIsDragging(true)}
                onMouseUp={() => setIsDragging(false)}
                onTouchStart={() => setIsDragging(true)}
                onTouchEnd={() => setIsDragging(false)}
                className="volume-slider"
                aria-label="Volume slider"
              />
            </div>
          </div>

          {/* Mute Toggle Button */}
          <button
            className="speaker-icon"
            onClick={toggleMute}
            aria-label={isMuted ? "Unmute" : "Mute"}
          >
            <svg width="24" height="24" viewBox="0 0 24 24">
              {isMuted ? (
                <path fill="#999" d="M16.5 12A4.5 4.5 0 0 0 14 8.97v2.21l2.45 2.45c.03-.2.05-.41.05-.63zM19 12c0 .94-.2 1.82-.54 2.64l1.51 1.51A8.803 8.803 0 0 0 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.06a8.99 8.99 0 0 0 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z" />
              ) : volume === 0 ? (
                <path fill="#999" d="M3 9v6h4l5 5V4L7 9H3z" />
              ) : (
                <>
                  <path fill="#FF4D4D" d="M3 9v6h4l5 5V4L7 9H3z" />
                  <path fill="#FF4D4D" d="M16.5 12A4.5 4.5 0 0 0 14 8.97v8.05a4.47 4.47 0 0 0 2.5-4.02z" />
                  <path fill="#FF4D4D" d="M14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z" />
                </>
              )}
            </svg>
          </button>
        </div>
      </div>

      {/* Styles */}
      <style jsx>{`
        /* Height comes from the frame's 4:3 shape (App.css), never from the column
           around it, or the video stretches to fill a tall column and is cropped. */
        .video-player {
          position: relative;
          width: 100%;
        }

        .video-container {
          position: relative;
          width: 100%;
        }
        
        .video-container video {
          width: 100%;
          height: 100%;
          object-fit: cover;
          transition: opacity 0.3s ease;
        }
        
        .tap-for-sound {
          position: absolute;
          left: 50%;
          bottom: 16px;
          transform: translateX(-50%);
          z-index: 11;
          display: flex;
          align-items: center;
          gap: 8px;
          padding: 10px 18px;
          border: none;
          border-radius: 999px;
          background: rgba(0, 0, 0, 0.72);
          color: #fff;
          font-size: 15px;
          white-space: nowrap;
        }

        .volume-control {
          position: absolute;
          right: 16px;
          top: 16px;
          display: flex;
          flex-direction: column-reverse;
          align-items: center;
          gap: 8px;
          z-index: 10;
        }
        
        .volume-slider-container {
          height: 0;
          overflow: hidden;
          transition: height 0.3s cubic-bezier(0.17, 0.67, 0.32, 1.2);
        }
        
        .volume-slider-container.expanded {
          height: 120px;
        }
        
        .volume-track {
          width: 30px;
          height: 120px;
          background: rgba(255, 255, 255, 0.1);
          border-radius: 8px;
          position: relative;
          overflow: hidden;
          border: 1px solid rgba(255, 255, 255, 0.1);
          cursor: pointer;
        }
        
        .volume-fill {
          position: absolute;
          bottom: 0;
          left: 0;
          right: 0;
          background: #FF4D4D;
          border-radius: 6px;
          pointer-events: none;
        }
        
        .volume-slider {
          position: absolute;
          width: 100%;
          height: 100%;
          opacity: 0;
          cursor: pointer;
          z-index: 2;
          -webkit-appearance: slider-vertical;
          writing-mode: bt-lr;
        }
        
        .speaker-icon {
          cursor: pointer;
          padding: 12px;
          display: flex;
          align-items: center;
          justify-content: center;
          background: rgba(0, 0, 0, 0.5);
          border-radius: 50%;
          transition: all 0.2s ease;
          border: none;
          min-width: 48px;
          min-height: 48px;
        }
        
        .speaker-icon:hover {
          background: rgba(0, 0, 0, 0.7);
          transform: scale(1.1);
        }
        
        @media (hover: none) {
          .volume-slider-container {
            height: 120px;
            opacity: 0;
            transition: opacity 0.3s ease;
          }
          
          .volume-slider-container.expanded {
            opacity: 1;
          }
        }
        
        .volume-slider:focus-visible + .volume-fill {
          outline: 2px solid white;
          outline-offset: 2px;
        }
        
        button.speaker-icon:focus-visible {
          outline: 2px solid white;
          outline-offset: 2px;
        }
      `}</style>
    </div>
  );
}

export default VideoPlayer;
