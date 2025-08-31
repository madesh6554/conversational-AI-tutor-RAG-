import React, { useState, useEffect, useRef } from 'react';
import Mascot from './Mascot';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

// Emotion to mascot expression mapping
const emotionMap = {
  happy: '😊',
  thinking: '🤔',
  explaining: '🗣️',
  neutral: '😐',
};

export default function App() {
  const [listening, setListening] = useState(false);
  const [transcript, setTranscript] = useState('');
  const [response, setResponse] = useState(null);
  const [emotion, setEmotion] = useState('neutral');
  const [sources, setSources] = useState([]);
  const [speaking, setSpeaking] = useState(false);
  const recognitionRef = useRef(null);

  useEffect(() => {
    if (!('webkitSpeechRecognition' in window)) {
      alert('Speech Recognition not supported in this browser.');
      return;
    }
    const recognition = new window.webkitSpeechRecognition();
    recognition.lang = 'en-US';
    recognition.interimResults = false;
    recognition.continuous = false;

    recognition.onstart = () => setListening(true);
    recognition.onend = () => setListening(false);
    recognition.onerror = (event) => {
      console.error('Speech recognition error', event.error);
      setListening(false);
    };
    recognition.onresult = (event) => {
      const text = event.results[0][0].transcript;
      setTranscript(text);
      callApi(text);
    };

    recognitionRef.current = recognition;
  }, []);

  const startListening = () => {
    if (recognitionRef.current && !listening) {
      setTranscript('');
      setResponse(null);
      setEmotion('neutral');
      setSources([]);
      recognitionRef.current.start();
    }
  };

  const callApi = async (query) => {
    try {
      const res = await fetch(`${API_URL}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      });
      const data = await res.json();
      setResponse(data.text);
      setEmotion(data.emotion);
      setSources(data.sources);
      speakText(data.text);
    } catch (error) {
      console.error('API call error:', error);
    }
  };

  const speakText = (text) => {
    if ('speechSynthesis' in window) {
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = 'en-US';
      utterance.onstart = () => setSpeaking(true);
      utterance.onend = () => setSpeaking(false);
      window.speechSynthesis.speak(utterance);
    }
  };

  return (
    <div style={{ maxWidth: 600, margin: 'auto', padding: 20, fontFamily: 'Arial, sans-serif' }}>
      <h1>Conversational AI Tutor</h1>
      <button onClick={startListening} disabled={listening} style={{ fontSize: 20, padding: '10px 20px' }}>
        {listening ? 'Listening...' : '🎤 Speak'}
      </button>
      <Mascot emotion={emotion} speaking={speaking} />
      <div style={{ marginTop: 20, minHeight: 100, border: '1px solid #ccc', padding: 10 }}>
        <p><strong>Transcript:</strong> {transcript}</p>
        <p><strong>Response:</strong> {response}</p>
        <div>
          <strong>Sources:</strong>
          <ul>
            {sources.map((src, idx) => (
              <li key={idx}>{src}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
