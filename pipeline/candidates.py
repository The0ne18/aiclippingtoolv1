"""
Generate candidate clip segments from transcript.
"""
from typing import List, Dict
import re

def generate_candidates(
    transcript: List[Dict],
    duration_min: int = 30,
    duration_max: int = 60
) -> List[Dict]:
    """
    Generate candidate segments from transcript.
    Looks for hook phrases, questions, bold claims, numbers, etc.
    """
    candidates = []
    
    # Find hook anchors (questions, numbers, bold claims)
    hook_patterns = [
        r'\?',  # Questions
        r'\d+',  # Numbers
        r'(?:never|always|everyone|nobody|all|none)',  # Absolute claims
        r'(?:this|that|here|now)',  # Immediate references
        r'(?:secret|trick|hack|mistake|wrong)',  # Engagement words
    ]
    
    # Build full text with timestamps
    full_text = " ".join([seg["text"] for seg in transcript])
    
    # Generate candidates from each segment as potential start
    for i, seg in enumerate(transcript):
        start_time = seg["start"]
        
        # Check if this segment has hook potential
        has_hook = any(re.search(pattern, seg["text"], re.IGNORECASE) for pattern in hook_patterns)
        
        if not has_hook and i > 0:
            continue  # Skip non-hook segments unless it's the first
        
        # Try different durations
        for duration in [duration_min, (duration_min + duration_max) // 2, duration_max]:
            end_time = start_time + duration
            
            # Find segments that fit
            included_segments = [
                s for s in transcript
                if s["start"] >= start_time and s["end"] <= end_time
            ]
            
            if not included_segments:
                continue
            
            # Get transcript excerpt
            excerpt = " ".join([s["text"] for s in included_segments])
            
            # Snap to sentence boundaries (simplified)
            actual_start = included_segments[0]["start"]
            actual_end = included_segments[-1]["end"]
            
            if actual_end - actual_start < duration_min:
                continue  # Too short
            
            candidates.append({
                "start": actual_start,
                "end": min(actual_end, start_time + duration_max),
                "transcript_excerpt": excerpt,
                "hook_segment": seg["text"],
                "hook_score": 1.0 if has_hook else 0.5,
            })
    
    # Remove duplicates and sort by start time
    unique_candidates = []
    seen = set()
    for cand in sorted(candidates, key=lambda x: x["start"]):
        key = (round(cand["start"], 1), round(cand["end"], 1))
        if key not in seen:
            seen.add(key)
            unique_candidates.append(cand)
    
    return unique_candidates

