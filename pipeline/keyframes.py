"""
Extract keyframes for candidate clips (for Gemini multimodal scoring).
"""
import subprocess
from pathlib import Path
from typing import List, Dict
from PIL import Image

def extract_keyframes_for_clips(
    video_path: str,
    clips: List[Dict],
    workspace: Path
) -> Dict[str, List[str]]:
    """
    Extract 8-12 keyframes per clip:
    - 2 from first ~3 seconds (hook emphasis)
    - 6-8 evenly spaced
    - 1-2 near end (payoff)
    Returns dict mapping clip_id to list of keyframe image paths.
    """
    keyframes_dir = workspace / "keyframes"
    keyframes_dir.mkdir(exist_ok=True)
    
    keyframes_data = {}
    
    for clip in clips:
        clip_id = clip["id"]
        start = clip["start"]
        end = clip["end"]
        duration = end - start
        
        clip_keyframes = []
        
        # 2 frames from first 3 seconds (hook)
        hook_times = [
            start + 0.5,
            start + 2.0,
        ]
        
        # 6-8 evenly spaced frames
        num_middle = 8
        middle_times = [
            start + (duration * i / (num_middle + 1))
            for i in range(1, num_middle + 1)
        ]
        
        # 1-2 frames near end (payoff)
        payoff_times = [
            end - 2.0,
            end - 0.5,
        ]
        
        all_times = sorted(set(hook_times + middle_times + payoff_times))
        
        for i, timestamp in enumerate(all_times):
            if timestamp < start or timestamp > end:
                continue
            
            frame_path = keyframes_dir / f"{clip_id}_frame_{i:02d}.jpg"
            
            # Extract frame using ffmpeg
            subprocess.run([
                "ffmpeg",
                "-ss", str(timestamp),
                "-i", video_path,
                "-vframes", "1",
                "-q:v", "2",
                "-y",
                str(frame_path)
            ], check=True, capture_output=True)
            
            if frame_path.exists():
                clip_keyframes.append(str(frame_path))
        
        keyframes_data[clip_id] = clip_keyframes
    
    return keyframes_data

