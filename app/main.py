from fastapi import FastAPI
from app.api.tts import router as tts_router

app = FastAPI()


app.include_router(
    tts_router,
    prefix="/v1/tts",
    tags=["TTS"],
)

@app.get("/")
def read_root():
    return {"Hello": "World"}

