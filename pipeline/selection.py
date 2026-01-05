"""
Select top N clips with diversity constraints.
"""
from typing import List, Dict

def select_top_clips(
    scored_candidates: List[Dict],
    count: int = 10,
    duration_min: int = 30,
    duration_max: int = 60
) -> List[Dict]:
    """
    Select top N clips ensuring:
    - Duration within bounds
    - No overlapping timestamps
    - Spread across video (not clustered)
    """
    # Filter by duration
    valid = [
        c for c in scored_candidates
        if duration_min <= (c["end"] - c["start"]) <= duration_max
    ]
    
    if not valid:
        return []
    
    selected = []
    used_times = []  # Track used time ranges
    
    for candidate in sorted(valid, key=lambda x: x["score"], reverse=True):
        if len(selected) >= count:
            break
        
        start = candidate["start"]
        end = candidate["end"]
        
        # Check for overlap
        overlaps = any(
            not (end <= used_start or start >= used_end)
            for used_start, used_end in used_times
        )
        
        if overlaps:
            continue
        
        # Check spread (don't cluster in same minute)
        too_close = any(
            abs(start - used_start) < 60
            for used_start, _ in used_times
        )
        
        if too_close and len(selected) > 0:
            # Allow if we don't have enough yet
            if len(selected) < count * 0.7:
                pass  # Allow it
            else:
                continue  # Skip to maintain spread
        
        selected.append(candidate)
        used_times.append((start, end))
    
    # Add IDs
    for i, clip in enumerate(selected):
        clip["id"] = f"clip_{i+1}"
    
    return selected

