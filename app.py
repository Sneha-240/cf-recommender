from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from recommend import recommend

app = FastAPI(title="Codeforces Recommender")

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/recommend/{handle}")
def get_recommendations(handle: str, topic: Optional[str] = None):
    try:
        rating, picks = recommend(handle, topic)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"handle": handle, "topic": topic, "rating": rating, "problems": picks}