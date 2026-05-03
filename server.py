from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import time
import asyncio

# Import the existing logic from main.py
from main import (
    get_recommendations_parallel,
    get_recommendations_sequential,
    smart_normalize_query,
    close_http_client,
)

app = FastAPI(title="Music Recommender API")

# Allow any frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# This defines what the request body looks like
class RecommendRequest(BaseModel):
    genres: list[str] = []
    song_name: str = ""
    artist_name: str = ""

@app.get("/")
def root():
    return {"status": "ok", "message": "Music Recommender API is running"}

@app.post("/recommend")
async def recommend(req: RecommendRequest):
    # Normalize input exactly the way main.py does
    song_name, artist_name = await smart_normalize_query(
        req.song_name, req.artist_name
    )

    if not req.genres and not song_name and not artist_name:
        return {"error": "Provide at least one of: genres, song_name, artist_name"}

    # Run both modes and time them
    t1 = time.perf_counter()
    sequential_results = await get_recommendations_sequential(
        req.genres, song_name, artist_name
    )
    t2 = time.perf_counter()

    t3 = time.perf_counter()
    parallel_results = await get_recommendations_parallel(
        req.genres, song_name, artist_name
    )
    t4 = time.perf_counter()

    return {
        "input": {
            "genres":       req.genres,
            "song_name":    song_name,
            "artist_name":  artist_name,
        },
        "timing": {
            "sequential_seconds": round(t2 - t1, 3),
            "parallel_seconds":   round(t4 - t3, 3),
            "speedup":            round((t2 - t1) / (t4 - t3), 2) if (t4 - t3) > 0 else None,
        },
        "sequential_results": sequential_results[:15],
        "parallel_results":   parallel_results[:15],
    }

@app.on_event("shutdown")
async def shutdown():
    await close_http_client()