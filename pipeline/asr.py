"""
Transcription using faster-whisper.
"""
from pathlib import Path
from typing import List, Dict
from faster_whisper import WhisperModel
import torch

def transcribe_audio(audio_path: Path, model_size: str = "medium") -> List[Dict]:
    """
    Transcribe audio using faster-whisper.
    Returns list of segments with start, end, text, and confidence.
    """
    # Check for CUDA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    
    segments, info = model.transcribe(
        str(audio_path),
        beam_size=5,
        word_timestamps=True
    )
    
    transcript_segments = []
    for segment in segments:
        words = []
        for word in segment.words:
            words.append({
                "word": word.word,
                "start": word.start,
                "end": word.end,
                "confidence": word.probability
            })
        
        transcript_segments.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text,
            "confidence": segment.avg_logprob,
            "words": words
        })
    
    return transcript_segments

