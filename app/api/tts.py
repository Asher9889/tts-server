from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.providers.indic_parler_provider import IndicParlerProvider
from app.schemas.tts import TTSRequest

router = APIRouter()

provider = IndicParlerProvider()


@router.post("/stream")
async def stream_tts(request: TTSRequest):

    return StreamingResponse(
        provider.stream(request.text),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(provider.sampling_rate),
            "X-Channels": "1",
            "X-Sample-Format": "s16le",
        },
    )