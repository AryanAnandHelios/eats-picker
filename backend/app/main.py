"""FastAPI app. Later phases add routes and serve frontend/dist in production."""

from fastapi import FastAPI

app = FastAPI(title="Where We Eating")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}
