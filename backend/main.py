
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Yoga Pose Assessment API",
    description="API for webcam-based yoga pose assessment",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "Yoga Pose Assessment API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "yoga-pose-assessment"
    }
