"""
Local virality scoring based on extracted features.
"""
from typing import List, Dict

def score_candidates(
    candidates: List[Dict],
    transcript: List[Dict],
    metadata: Dict
) -> List[Dict]:
    """
    Score candidates using local features.
    Returns candidates with added 'score' and 'features' fields.
    """
    scored = []
    
    for cand in candidates:
        features = extract_features(cand, transcript, metadata)
        score = compute_local_score(features)
        
        cand["score"] = score
        cand["features"] = features
        scored.append(cand)
    
    # Sort by score descending
    return sorted(scored, key=lambda x: x["score"], reverse=True)

def extract_features(candidate: Dict, transcript: List[Dict], metadata: Dict) -> Dict:
    """Extract features for a candidate clip."""
    start = candidate["start"]
    end = candidate["end"]
    duration = end - start
    
    # Get transcript for this window
    window_segments = [
        s for s in transcript
        if s["start"] >= start and s["end"] <= end
    ]
    
    if not window_segments:
        return {}
    
    full_text = " ".join([s["text"] for s in window_segments])
    first_segment = window_segments[0]["text"] if window_segments else ""
    
    # Hook strength (first 3-7 seconds)
    hook_window = [s for s in window_segments if s["start"] < start + 7]
    hook_text = " ".join([s["text"] for s in hook_window])
    
    hook_indicators = sum([
        "?" in hook_text,
        any(char.isdigit() for char in hook_text),
        any(word in hook_text.lower() for word in ["never", "always", "secret", "trick", "hack"]),
    ])
    hook_strength = min(hook_indicators / 3.0, 1.0)
    
    # Clarity (ASR confidence)
    avg_confidence = sum(s.get("confidence", 0.5) for s in window_segments) / len(window_segments)
    
    # Speech rate (words per second)
    total_words = len(full_text.split())
    speech_rate = total_words / duration if duration > 0 else 0
    
    # Information density (numbers, keywords)
    numbers = len([c for c in full_text if c.isdigit()])
    info_density = (numbers + total_words) / duration if duration > 0 else 0
    
    # Value keywords (fitness/health)
    value_keywords = [
        "form", "technique", "tip", "mistake", "avoid", "correct",
        "protein", "calorie", "workout", "exercise", "muscle", "strength"
    ]
    value_count = sum(1 for word in value_keywords if word in full_text.lower())
    
    # Story arc (setup -> payoff)
    # Simplified: check if first and last segments are different in sentiment/energy
    has_arc = len(window_segments) > 3  # Multiple segments suggest progression
    
    return {
        "hook_strength": hook_strength,
        "clarity": avg_confidence,
        "speech_rate": speech_rate,
        "info_density": info_density,
        "value_keywords": value_count,
        "has_arc": 1.0 if has_arc else 0.0,
        "duration": duration,
    }

def compute_local_score(features: Dict) -> float:
    """Compute local virality score from features."""
    if not features:
        return 0.0
    
    # Weighted combination
    score = (
        features.get("hook_strength", 0) * 0.25 +
        features.get("clarity", 0) * 0.20 +
        min(features.get("speech_rate", 0) / 3.0, 1.0) * 0.15 +  # Normalize speech rate
        min(features.get("info_density", 0) / 5.0, 1.0) * 0.15 +  # Normalize info density
        min(features.get("value_keywords", 0) / 5.0, 1.0) * 0.15 +
        features.get("has_arc", 0) * 0.10
    )
    
    # Duration penalty (prefer 30-60s)
    duration = features.get("duration", 0)
    if duration < 30:
        score *= 0.7  # Too short
    elif duration > 60:
        score *= 0.8  # Too long
    
    return score * 100  # Scale to 0-100

