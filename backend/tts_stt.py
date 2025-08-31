import os
from typing import Optional, Dict, Any, Union, BinaryIO
from abc import ABC, abstractmethod
import base64
import requests
import boto3
from elevenlabs import generate, set_api_key as set_elevenlabs_key
from openai import OpenAI

class TTSProvider(ABC):
    """Base class for TTS providers"""
    @abstractmethod
    def synthesize_speech(self, text: str, **kwargs) -> bytes:
        """Convert text to speech"""
        pass

class STTProvider(ABC):
    """Base class for STT providers"""
    @abstractmethod
    def transcribe(self, audio_data: bytes, **kwargs) -> str:
        """Convert speech to text"""
        pass

# ===== TTS Providers =====

class WebSpeechTTS(TTSProvider):
    """Default Web Speech API (browser-based)"""
    def synthesize_speech(self, text: str, **kwargs) -> bytes:
        # In the browser, this would use the Web Speech API
        # For backend, we'll just return empty bytes and let the frontend handle it
        return b''

class GoogleTTS(TTSProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('GOOGLE_TTS_API_KEY')
        if not self.api_key:
            raise ValueError("GOOGLE_TTS_API_KEY is required for Google TTS")
    
    def synthesize_speech(self, text: str, language_code: str = 'en-US', **kwargs) -> bytes:
        from google.cloud import texttospeech
        
        client = texttospeech.TextToSpeechClient()
        synthesis_input = texttospeech.SynthesisInput(text=text)
        
        voice = texttospeech.VoiceSelectionParams(
            language_code=language_code,
            ssml_gender=texttospeech.SsmlVoiceGender.NEUTRAL
        )
        
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3
        )
        
        response = client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config
        )
        
        return response.audio_content

class ElevenLabsTTS(TTSProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('ELEVEN_LABS_API_KEY')
        if not self.api_key:
            raise ValueError("ELEVEN_LABS_API_KEY is required for ElevenLabs TTS")
        set_elevenlabs_key(self.api_key)
    
    def synthesize_speech(self, text: str, voice_id: str = "21m00Tcm4TlvDq8ikWAM", **kwargs) -> bytes:
        audio = generate(
            text=text,
            voice=voice_id,
            model="eleven_monolingual_v1"
        )
        return audio

class AWSPollyTTS(TTSProvider):
    def __init__(self, aws_access_key_id: Optional[str] = None, 
                 aws_secret_access_key: Optional[str] = None, 
                 region_name: str = 'us-east-1'):
        self.client = boto3.client(
            'polly',
            aws_access_key_id=aws_access_key_id or os.getenv('AWS_ACCESS_KEY_ID'),
            aws_secret_access_key=aws_secret_access_key or os.getenv('AWS_SECRET_ACCESS_KEY'),
            region_name=region_name
        )
    
    def synthesize_speech(self, text: str, voice_id: str = 'Joanna', **kwargs) -> bytes:
        response = self.client.synthesize_speech(
            Text=text,
            OutputFormat='mp3',
            VoiceId=voice_id,
            Engine='neural'
        )
        return response['AudioStream'].read()

# ===== STT Providers =====

class GoogleSTT(STTProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('GOOGLE_STT_API_KEY')
        if not self.api_key:
            raise ValueError("GOOGLE_STT_API_KEY is required for Google STT")
    
    def transcribe(self, audio_data: bytes, language_code: str = 'en-US', **kwargs) -> str:
        from google.cloud import speech
        
        client = speech.SpeechClient()
        audio = speech.RecognitionAudio(content=audio_data)
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code=language_code,
        )
        
        response = client.recognize(config=config, audio=audio)
        return response.results[0].alternatives[0].transcript

class WhisperSTT(STTProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for Whisper STT")
        self.client = OpenAI(api_key=self.api_key)
    
    def transcribe(self, audio_data: bytes, **kwargs) -> str:
        # Save audio to a temporary file
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as f:
            f.write(audio_data)
            temp_path = f.name
        
        try:
            with open(temp_path, 'rb') as audio_file:
                transcript = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file
                )
            return transcript.text
        finally:
            os.unlink(temp_path)

class AWSTranscribe(STTProvider):
    def __init__(self, aws_access_key_id: Optional[str] = None, 
                 aws_secret_access_key: Optional[str] = None, 
                 region_name: str = 'us-east-1'):
        self.client = boto3.client(
            'transcribe',
            aws_access_key_id=aws_access_key_id or os.getenv('AWS_ACCESS_KEY_ID'),
            aws_secret_access_key=aws_secret_access_key or os.getenv('AWS_SECRET_ACCESS_KEY'),
            region_name=region_name
        )
        self.s3 = boto3.client('s3')
    
    def transcribe(self, audio_data: bytes, language_code: str = 'en-US', **kwargs) -> str:
        import uuid
        
        # Upload audio to S3 (you'll need to set up an S3 bucket)
        bucket_name = os.getenv('AWS_S3_BUCKET_NAME')
        if not bucket_name:
            raise ValueError("AWS_S3_BUCKET_NAME is required for AWS Transcribe")
            
        object_key = f"audio/{uuid.uuid4()}.wav"
        self.s3.put_object(
            Bucket=bucket_name,
            Key=object_key,
            Body=audio_data
        )
        
        # Start transcription job
        job_name = f"transcribe-{uuid.uuid4()}"
        self.client.start_transcription_job(
            TranscriptionJobName=job_name,
            Media={'MediaFileUri': f's3://{bucket_name}/{object_key}'},
            MediaFormat='wav',
            LanguageCode=language_code
        )
        
        # Wait for transcription to complete
        while True:
            status = self.client.get_transcription_job(TranscriptionJobName=job_name)
            if status['TranscriptionJob']['TranscriptionJobStatus'] in ['COMPLETED', 'FAILED']:
                break
            time.sleep(5)
        
        if status['TranscriptionJob']['TranscriptionJobStatus'] == 'FAILED':
            raise Exception("Transcription job failed")
        
        # Get transcription result
        transcript_uri = status['TranscriptionJob']['Transcript']['TranscriptFileUri']
        transcript_response = requests.get(transcript_uri)
        transcript_data = transcript_response.json()
        
        # Clean up
        self.s3.delete_object(Bucket=bucket_name, Key=object_key)
        
        return transcript_data['results']['transcripts'][0]['transcript']

# Factory functions
def get_tts_provider(provider: str, **kwargs) -> TTSProvider:
    """Factory function to get a TTS provider"""
    providers = {
        'webspeech': WebSpeechTTS,
        'google': GoogleTTS,
        'elevenlabs': ElevenLabsTTS,
        'aws_polly': AWSPollyTTS
    }
    
    provider_class = providers.get(provider.lower())
    if not provider_class:
        raise ValueError(f"Unsupported TTS provider: {provider}")
    
    return provider_class(**kwargs)

def get_stt_provider(provider: str, **kwargs) -> STTProvider:
    """Factory function to get an STT provider"""
    providers = {
        'google': GoogleSTT,
        'whisper': WhisperSTT,
        'aws_transcribe': AWSTranscribe
    }
    
    provider_class = providers.get(provider.lower())
    if not provider_class:
        raise ValueError(f"Unsupported STT provider: {provider}")
    
    return provider_class(**kwargs)
