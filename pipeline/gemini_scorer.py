"""
Gemini multimodal re-scoring for top candidates.
"""
import json
import base64
from typing import List, Dict, Optional
import google.generativeai as genai
from pathlib import Path

# TikTok-first fitness/health rubric
RUBRIC_PROMPT = """You are a TikTok-first short-form judge for fitness/health clips.
Evaluate this candidate clip for virality potential on TikTok (also works on Reels/Shorts).

Audience: general fitness + health, not clinicians.
Goal: clips that get high watch time, shares, saves, and comments.
IMPORTANT: Penalize unsafe/dubious health claims and "miracle" language. Prefer accurate, responsible framing.

Input:
1) Transcript (with timestamps) for this 30–60s window.
2) Keyframes from the same window (in order).

Return ONLY valid JSON matching the schema. No extra text.

Scoring rubric:
- HookFirst2Seconds (0-20): pattern interrupt in first 1–2s (bold claim, question, "do this not that", surprising stat) visible in keyframes+transcript
- ValueDensity (0-15): actionable takeaway quickly (form cue, nutrition tip, myth-bust, routine)
- ClarityAndEditability (0-10): clean cut points, minimal rambling
- PayoffIn30to60 (0-15): setup → payoff within the window
- NoveltyOrContrarianAngle (0-10): non-obvious insight without being reckless
- VisualDemonstration (0-10): keyframes show movement/demo/on-screen text
- ShareabilityAndRelatability (0-10): "send to a gym friend" potential
- CredibilityAndSafety (0-10): penalize unsafe/dubious medical claims, "miracle" language
- Loopability (-5 to +5): encourages replay (tease/recap/punchline)

Return JSON with this exact structure:
{
  "final_score": 0,
  "subs": {
    "hook_first_2_seconds": 0,
    "value_density": 0,
    "clarity_and_editability": 0,
    "payoff_in_30_to_60": 0,
    "novelty_or_contrarian_angle": 0,
    "visual_demonstration": 0,
    "shareability_and_relatability": 0,
    "credibility_and_safety": 0,
    "loopability": 0
  },
  "verdict": "pick|maybe|reject",
  "why": ["..."],
  "risks": ["..."],
  "edit_suggestions": ["..."],
  "best_platform_fit": ["tiktok", "reels", "shorts"],
  "confidence": 0
}"""

async def gemini_rescore(
    top_candidates: List[Dict],
    transcript: List[Dict],
    keyframes_data: Dict[str, List[str]],
    api_key: str
) -> List[Dict]:
    """
    Re-score top candidates using Gemini multimodal (transcript + keyframes).
    """
    genai.configure(api_key=api_key)
    # Use gemini-1.5-flash for multimodal (faster and cheaper)
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
    except:
        # Fallback to older model name if needed
        model = genai.GenerativeModel("gemini-pro-vision")
    
    rescored = []
    
    for candidate in top_candidates:
        clip_id = candidate["id"]
        start = candidate["start"]
        end = candidate["end"]
        
        # Get transcript for this window
        window_segments = [
            s for s in transcript
            if s["start"] >= start and s["end"] <= end
        ]
        
        transcript_text = "\n".join([
            f"[{s['start']:.1f}s-{s['end']:.1f}s] {s['text']}"
            for s in window_segments
        ])
        
        # Get keyframes
        keyframe_paths = keyframes_data.get(clip_id, [])
        
        if not keyframe_paths:
            # No keyframes, skip Gemini scoring
            rescored.append(candidate)
            continue
        
        try:
            # Load keyframe images
            from PIL import Image
            keyframe_images = []
            for path in keyframe_paths:
                img = Image.open(path)
                keyframe_images.append(img)
            
            # Build prompt
            prompt = f"""{RUBRIC_PROMPT}

Transcript:
{transcript_text}

Evaluate the clip using the keyframes provided (in chronological order)."""
            
            # Call Gemini with prompt and images
            # For gemini-1.5 models, pass images directly in the content list
            content_parts = [prompt] + keyframe_images
            response = model.generate_content(content_parts)
            
            # Parse JSON from response
            response_text = response.text
            # Extract JSON (handle markdown code blocks)
            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            elif "```" in response_text:
                json_start = response_text.find("```") + 3
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            
            gemini_result = json.loads(response_text)
            
            # Update candidate with Gemini scores
            candidate["gemini_score"] = gemini_result.get("final_score", candidate["score"])
            candidate["gemini_rationale"] = gemini_result
            candidate["score"] = candidate["gemini_score"]  # Use Gemini score as final
            
            rescored.append(candidate)
            
        except Exception as e:
            print(f"Gemini scoring failed for {clip_id}: {e}")
            # Fall back to local score
            rescored.append(candidate)
    
    # Re-sort by new scores
    return sorted(rescored, key=lambda x: x.get("gemini_score", x["score"]), reverse=True)

