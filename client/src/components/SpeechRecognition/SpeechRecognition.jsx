import React, { useState, useImperativeHandle, forwardRef } from 'react';
import './SpeechRecognition.css';
import config from '../../config/config.js';

const SpeechRecognition = forwardRef(({ onTranscript }, ref) => {
    const [isListening, setIsListening] = useState(false);
    const [recognition, setRecognition] = useState(null);

    const createRecognition = () => {
        if ('webkitSpeechRecognition' in window) {
            const recognition = new window.webkitSpeechRecognition();
            recognition.continuous = true;
            recognition.interimResults = false;
            recognition.lang = config.LANGUAGE === 'el' ? 'el-GR' : 'en-US';

            recognition.onresult = (event) => {
                const transcript = Array.from(event.results)
                    .map(result => result[0].transcript)
                    .join('');

                onTranscript(transcript);
            };

            recognition.onerror = (event) => {
                console.error('Speech recognition error:', event.error);
                setIsListening(false);
            };

            recognition.onend = () => {
                setIsListening(false);
            };

            return recognition;
        }
        return null;
    };

    const stopListening = () => {
        if (recognition && isListening) {
            recognition.stop();
            setIsListening(false);
        }
    };

    useImperativeHandle(ref, () => ({
        stopListening
    }));

    const toggleListening = () => {
        if (isListening) {
            if (recognition) {
                recognition.stop();
            }
            setIsListening(false);
        } else {
            const newRecognition = createRecognition();
            if (newRecognition) {
                setRecognition(newRecognition);
                newRecognition.start();
                setIsListening(true);
            }
        }
    };

    // Firefox and some other browsers have no speech input; hide the button there.
    if (!('webkitSpeechRecognition' in window)) return null;

    return (
        <button 
            className={`speech-button ${isListening ? 'listening' : ''}`}
            onClick={toggleListening}
            title={isListening ? 'Stop listening' : 'Start listening'}
        >
            <i className={`fas ${isListening ? 'fa-stop' : 'fa-microphone'}`}></i>
        </button>
    );
});

export default SpeechRecognition;
