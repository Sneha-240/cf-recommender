from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException
from recommend import recommend

app = FastAPI(title="Codeforces Recommender")

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/recommend/{handle}")
def get_recommendations(handle: str):
    try:
        rating, picks = recommend(handle)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"handle": handle, "rating": rating, "problems": picks}