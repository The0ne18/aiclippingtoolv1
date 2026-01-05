"""
Python worker service for AI clipping tool.
Handles video processing, transcription, candidate generation, scoring, and export.
"""
import asyncio
import json
import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from pipeline.preprocess import preprocess_video
from pipeline.asr import transcribe_audio
from pipeline.candidates import generate_candidates
from pipeline.scoring import score_candidates
from pipeline.selection import select_top_clips
from pipeline.keyframes import extract_keyframes_for_clips
from pipeline.gemini_scorer import gemini_rescore
from pipeline.render import render_clips, export_captions, export_report

app = FastAPI(title="AI Clipping Worker")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database setup
DB_PATH = Path("data/clipping.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY,
            video_path TEXT,
            status TEXT,
            progress REAL,
            settings TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS clips (
            id TEXT PRIMARY KEY,
            run_id TEXT,
            start_time REAL,
            end_time REAL,
            score REAL,
            transcript TEXT,
            features TEXT,
            gemini_score REAL,
            gemini_rationale TEXT,
            FOREIGN KEY (run_id) REFERENCES runs(id)
        )
    """)
    conn.commit()
    conn.close()

init_db()

class AnalysisRequest(BaseModel):
    video_path: str
    run_id: str
    settings: Dict

class RunStatus(BaseModel):
    run_id: str
    progress: float
    status: str
    clips: Optional[List[Dict]] = None

@app.post("/start_analysis")
async def start_analysis(request: AnalysisRequest):
    """Start video analysis pipeline."""
    run_id = request.run_id
    
    # Update database
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT OR REPLACE INTO runs (id, video_path, status, progress, settings) VALUES (?, ?, ?, ?, ?)",
        (run_id, request.video_path, "processing", 0.0, json.dumps(request.settings))
    )
    conn.commit()
    conn.close()
    
    # Run analysis in background
    asyncio.create_task(run_analysis_pipeline(request))
    
    return {"run_id": run_id, "status": "started"}

async def run_analysis_pipeline(request: AnalysisRequest):
    """Run the complete analysis pipeline."""
    run_id = request.run_id
    video_path = request.video_path
    settings = request.settings
    
    try:
        update_progress(run_id, 0.1, "preprocessing")
        
        # 1. Preprocess video
        workspace = Path(f"data/workspace/{run_id}")
        workspace.mkdir(parents=True, exist_ok=True)
        
        metadata = preprocess_video(video_path, workspace)
        update_progress(run_id, 0.2, "transcribing")
        
        # 2. Transcribe
        transcript = transcribe_audio(
            workspace / "audio.wav",
            model_size=settings.get("whisper_model", "medium")
        )
        update_progress(run_id, 0.4, "generating_candidates")
        
        # 3. Generate candidates
        candidates = generate_candidates(
            transcript,
            duration_min=settings.get("duration_min", 30),
            duration_max=settings.get("duration_max", 60)
        )
        update_progress(run_id, 0.5, "scoring")
        
        # 4. Local scoring
        scored_candidates = score_candidates(candidates, transcript, metadata)
        update_progress(run_id, 0.6, "selecting")
        
        # 5. Select top N
        top_candidates = select_top_clips(
            scored_candidates,
            count=settings.get("clip_count", 10),
            duration_min=settings.get("duration_min", 30),
            duration_max=settings.get("duration_max", 60)
        )
        update_progress(run_id, 0.7, "extracting_keyframes")
        
        # 6. Extract keyframes for Gemini
        keyframes_data = extract_keyframes_for_clips(
            video_path,
            top_candidates,
            workspace
        )
        update_progress(run_id, 0.8, "gemini_scoring")
        
        # 7. Gemini rescore (if enabled)
        if settings.get("gemini_enabled", True) and settings.get("gemini_api_key"):
            top_candidates = await gemini_rescore(
                top_candidates,
                transcript,
                keyframes_data,
                settings.get("gemini_api_key")
            )
        
        update_progress(run_id, 0.9, "rendering")
        
        # 8. Render clips
        output_dir = workspace / "clips"
        output_dir.mkdir(exist_ok=True)
        
        clip_files = render_clips(video_path, top_candidates, output_dir)
        
        # 9. Export captions and report
        export_captions(top_candidates, transcript, output_dir)
        export_report(top_candidates, metadata, output_dir)
        
        # Save clips to database
        conn = sqlite3.connect(DB_PATH)
        for i, clip in enumerate(top_candidates):
            conn.execute(
                """INSERT INTO clips 
                   (id, run_id, start_time, end_time, score, transcript, features, gemini_score, gemini_rationale)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"{run_id}_clip_{i}",
                    run_id,
                    clip["start"],
                    clip["end"],
                    clip["score"],
                    clip.get("transcript_excerpt", ""),
                    json.dumps(clip.get("features", {})),
                    clip.get("gemini_score"),
                    json.dumps(clip.get("gemini_rationale", {}))
                )
            )
        conn.commit()
        conn.close()
        
        update_progress(run_id, 1.0, "completed", clips=top_candidates)
        
    except Exception as e:
        update_progress(run_id, -1, f"error: {str(e)}")
        raise

def update_progress(run_id: str, progress: float, status: str, clips: Optional[List] = None):
    """Update run progress in database."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE runs SET progress = ?, status = ? WHERE id = ?",
        (progress, status, run_id)
    )
    conn.commit()
    conn.close()

@app.get("/status/{run_id}")
async def get_status(run_id: str):
    """Get analysis status."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute(
        "SELECT status, progress FROM runs WHERE id = ?",
        (run_id,)
    )
    row = cursor.fetchone()
    
    if not row:
        raise HTTPException(status_code=404, detail="Run not found")
    
    status, progress = row
    
    # Get clips if completed
    clips = None
    if status == "completed":
        cursor = conn.execute(
            """SELECT id, start_time, end_time, score, transcript, gemini_rationale
               FROM clips WHERE run_id = ? ORDER BY score DESC""",
            (run_id,)
        )
        clips = []
        for row in cursor.fetchall():
            clip_id, start, end, score, transcript, gemini_rationale = row
            clip_data = {
                "id": clip_id,
                "start": start,
                "end": end,
                "score": score,
                "transcript": transcript,
            }
            if gemini_rationale:
                rationale = json.loads(gemini_rationale)
                clip_data["why"] = rationale.get("why", [])
                clip_data["verdict"] = rationale.get("verdict")
            clips.append(clip_data)
    
    conn.close()
    
    return {
        "run_id": run_id,
        "progress": progress,
        "status": status,
        "clips": clips
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

