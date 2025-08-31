# System Architecture Slides

## Overview

- STT (Speech to Text) → API → RAG (Retrieval-Augmented Generation) → TTS (Text to Speech) → Mascot UI

## Components

1. STT Integration
2. Backend API with RAG pipeline
3. Frontend Mascot UI
4. TTS Integration

## Flow

User speaks → STT converts speech to text → Backend API processes query using RAG → Response with text, emotion, and sources → TTS converts response to speech → Mascot animates and speaks

