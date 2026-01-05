"""
Video preprocessing: extract audio, generate proxy, collect metadata.
"""
import subprocess
import json
from pathlib import Path
from typing import Dict

def preprocess_video(video_path: str, workspace: Path) -> Dict:
    """Preprocess video: extract audio, generate proxy, get metadata."""
    
    # Extract audio (16kHz mono WAV for ASR)
    audio_path = workspace / "audio.wav"
    subprocess.run([
        "ffmpeg", "-i", video_path,
        "-ar", "16000",
        "-ac", "1",
        "-y",
        str(audio_path)
    ], check=True, capture_output=True)
    
    # Generate low-res proxy for preview
    proxy_path = workspace / "proxy.mp4"
    subprocess.run([
        "ffmpeg", "-i", video_path,
        "-vf", "scale=640:-1",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "28",
        "-y",
        str(proxy_path)
    ], check=True, capture_output=True)
    
    # Get metadata
    result = subprocess.run([
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path
    ], capture_output=True, text=True, check=True)
    
    probe_data = json.loads(result.stdout)
    
    video_stream = next(
        (s for s in probe_data["streams"] if s["codec_type"] == "video"),
        None
    )
    
    metadata = {
        "duration": float(probe_data["format"].get("duration", 0)),
        "fps": eval(video_stream["r_frame_rate"]) if video_stream else 30.0,
        "width": video_stream.get("width", 1920) if video_stream else 1920,
        "height": video_stream.get("height", 1080) if video_stream else 1080,
        "codec": video_stream.get("codec_name", "unknown") if video_stream else "unknown",
    }
    
    # Save metadata
    with open(workspace / "metadata.json", "w") as f:
        json.dump(metadata, f)
    
    return metadata

