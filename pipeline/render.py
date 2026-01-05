"""
Render clips and export captions/reports.
"""
import subprocess
import json
from pathlib import Path
from typing import List, Dict

def render_clips(
    video_path: str,
    clips: List[Dict],
    output_dir: Path
) -> List[str]:
    """Render each clip to MP4."""
    clip_files = []
    
    for clip in clips:
        clip_id = clip["id"]
        start = clip["start"]
        duration = clip["end"] - clip["start"]
        
        output_path = output_dir / f"{clip_id}.mp4"
        
        subprocess.run([
            "ffmpeg",
            "-ss", str(start),
            "-i", video_path,
            "-t", str(duration),
            "-c:v", "libx264",
            "-c:a", "aac",
            "-preset", "medium",
            "-crf", "23",
            "-y",
            str(output_path)
        ], check=True, capture_output=True)
        
        clip_files.append(str(output_path))
    
    return clip_files

def export_captions(
    clips: List[Dict],
    transcript: List[Dict],
    output_dir: Path
):
    """Export SRT and VTT caption files for each clip."""
    for clip in clips:
        clip_id = clip["id"]
        start = clip["start"]
        end = clip["end"]
        
        # Get transcript segments for this clip
        window_segments = [
            s for s in transcript
            if s["start"] >= start and s["end"] <= end
        ]
        
        # Generate SRT
        srt_path = output_dir / f"{clip_id}.srt"
        with open(srt_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(window_segments, 1):
                seg_start = seg["start"] - start
                seg_end = seg["end"] - start
                
                f.write(f"{i}\n")
                f.write(f"{format_srt_time(seg_start)} --> {format_srt_time(seg_end)}\n")
                f.write(f"{seg['text']}\n\n")
        
        # Generate VTT
        vtt_path = output_dir / f"{clip_id}.vtt"
        with open(vtt_path, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n")
            for seg in window_segments:
                seg_start = seg["start"] - start
                seg_end = seg["end"] - start
                
                f.write(f"{format_vtt_time(seg_start)} --> {format_vtt_time(seg_end)}\n")
                f.write(f"{seg['text']}\n\n")

def format_srt_time(seconds: float) -> str:
    """Format time for SRT (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def format_vtt_time(seconds: float) -> str:
    """Format time for VTT (HH:MM:SS.mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"

def export_report(
    clips: List[Dict],
    metadata: Dict,
    output_dir: Path
):
    """Export JSON report with all clip data."""
    report = {
        "metadata": metadata,
        "clips": [
            {
                "id": clip["id"],
                "start": clip["start"],
                "end": clip["end"],
                "duration": clip["end"] - clip["start"],
                "score": clip["score"],
                "transcript": clip.get("transcript_excerpt", ""),
                "features": clip.get("features", {}),
                "gemini_rationale": clip.get("gemini_rationale", {}),
            }
            for clip in clips
        ]
    }
    
    report_path = output_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

