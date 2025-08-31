import React from 'react';

// Simple mascot component with mouth animation and emotion-based expression
export default function Mascot({ emotion, speaking }) {
  const mouthStyle = {
    width: 60,
    height: 20,
    backgroundColor: 'red',
    borderRadius: '0 0 30px 30px',
    margin: '0 auto',
    transition: 'all 0.3s ease',
    transformOrigin: 'center',
    animation: speaking ? 'mouthMove 0.5s infinite' : 'none',
  };

  const expressionMap = {
    happy: '😊',
    thinking: '🤔',
    explaining: '🗣️',
    neutral: '😐',
  };

  return (
    <div style={{ textAlign: 'center', fontSize: 100 }}>
      <div>{expressionMap[emotion] || '😐'}</div>
      <div style={mouthStyle}></div>
      <style>{`
        @keyframes mouthMove {
          0%, 100% { transform: scaleY(1); }
          50% { transform: scaleY(1.5); }
        }
      `}</style>
    </div>
  );
}
