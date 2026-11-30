import React, { useState, useEffect, useRef } from "react";
import { Link, useLocation } from "react-router-dom";
import "./Navbar.css";
import config from '../../config/config.js';
import { currentTheme, setTheme } from '../../theme.js';

const Navbar = ({ galleryCount = 0 }) => {
    const [showMenu, setShowMenu] = useState(false);
    const onGallery = useLocation().pathname === '/gallery';
    const [theme, setThemeShown] = useState(currentTheme);
    const toggleTheme = () => {
        const next = theme === 'dark' ? 'light' : 'dark';
        setTheme(next);
        setThemeShown(next);
    };
    const [selectedVoice, setSelectedVoice] = useState(() => {
        const saved = localStorage.getItem('selectedVoice');
        try {
            const voice = saved ? JSON.parse(saved) : null;
            return voice?.fullName === config.PERSONA_DISPLAY_NAME ? voice : null;
        } catch {
            return null;
        }
    });
    const menuRef = useRef(null);

    const personalities = [
        { name: config.PERSONA_DISPLAY_NAME, fullName: config.PERSONA_DISPLAY_NAME, path: "/", image: config.PORTRAIT }
    ];

    useEffect(() => {
        if (selectedVoice) {
            localStorage.setItem('selectedVoice', JSON.stringify(selectedVoice));
        }
    }, [selectedVoice]);

    useEffect(() => {
        const handleClickOutside = (event) => {
            if (menuRef.current && !menuRef.current.contains(event.target)) {
                setShowMenu(false);
            }
        };

        document.addEventListener('mousedown', handleClickOutside);
        return () => {
            document.removeEventListener('mousedown', handleClickOutside);
        };
    }, []);

    const handleVoiceSelect = (personality) => {
        setSelectedVoice(personality);
        setShowMenu(false);
    };

    // On this computer the menu can add a persona (in the setup page). On the hosted
    // page, a menu with one persona and nothing else to do is left out.
    const showVoices = Boolean(config.ADD_PERSONA_URL) || personalities.length > 1;

    return (
        <nav className="navbar navbar-expand-lg shadow-sm custom-navbar-css">
            <div className="container-fluid">
                {/* Left - Personality Menu */}
                <div className="personality-menu" ref={menuRef}>
                    {showVoices && <div className="voice-selector">
                        <button 
                            className="personality-menu-button"
                            onClick={() => setShowMenu(!showMenu)}
                        >
                            <i className="fas fa-user-circle"></i>
                            <span>Voices</span>
                        </button>
                        {selectedVoice && (
                            <span className="selected-voice">{selectedVoice.fullName}</span>
                        )}
                    </div>}
                    {showVoices && showMenu && (
                        <div className="personality-dropdown">
                            {personalities.map((personality, index) => (
                                <a 
                                    key={index}
                                    href={personality.path}
                                    className="personality-option"
                                    onClick={(e) => {
                                        // Already on this persona's page: don't reload and lose the conversation.
                                        if (window.location.pathname === personality.path) e.preventDefault();
                                        handleVoiceSelect(personality);
                                    }}
                                >
                                    {personality.image && <img
                                        src={personality.image} 
                                        alt={personality.fullName}
                                        className="personality-image"
                                    />}
                                    <span className="personality-fullname">{personality.fullName}</span>
                                </a>
                            ))}
                            {config.ADD_PERSONA_URL && (
                                <a
                                    href={config.ADD_PERSONA_URL}
                                    className="personality-option add-persona"
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    onClick={() => setShowMenu(false)}
                                >
                                    <span className="add-persona-icon" aria-hidden="true">+</span>
                                    <span className="personality-fullname">Add persona</span>
                                </a>
                            )}
                            <div className="pilot-message">
                                This is a pilot program. More voices will be developed as resources become available.
                            </div>
                        </div>
                    )}
                </div>

                {/* Center - Hibiki AI Logo */}
                <div className="collapse navbar-collapse justify-content-center" id="navbarNav">
                    <a href="/" className="navbar-brand">
                        <img
                            src="/logo/hibiki_logo.png"
                            alt="Hibiki AI Logo"
                            className="logo hibiki-logo"
                        />
                    </a>
                </div>

                {/* Local controls stay in Hibiki's guarded setup app. */}
                <div className="ms-auto d-flex align-items-center gap-3">
                    <button
                        type="button"
                        className="theme-toggle"
                        onClick={toggleTheme}
                        aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
                        title={theme === 'dark' ? 'Light mode' : 'Dark mode'}
                    >
                        <i className={`fas ${theme === 'dark' ? 'fa-sun' : 'fa-moon'}`} aria-hidden="true"></i>
                    </button>
                    {/* In-page links: switching keeps the conversation. */}
                    {onGallery
                        ? <Link to="/" className="nav-link about-link">Chat</Link>
                        : <Link to="/gallery" className="nav-link about-link gallery-link">
                            Gallery{galleryCount > 0 && <span className="gallery-count">{galleryCount}</span>}
                          </Link>}
                    {config.SETTINGS_URL && <a href={config.SETTINGS_URL} className="nav-link about-link" target="_blank" rel="noopener noreferrer">
                        Settings
                    </a>}
                    <a href="/about" className="nav-link about-link" target="_blank" rel="noopener noreferrer">
                        About
                    </a>
                </div>
            </div>
        </nav>
    );
};

export default Navbar;
