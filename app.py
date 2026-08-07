# app.py
import os
import io
import re
import tempfile
import subprocess
import shutil
import torch
import soundfile as sf
import numpy as np
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from kokoro_vietnamese import KokoroVietnamese
from kokoro import KPipeline

app = FastAPI(title="Kokoro Distributed TTS Engine")
security = HTTPBearer()
API_TOKEN = os.getenv("API_TOKEN", "my_super_secret_token_123")

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials.credentials != API_TOKEN:
        raise HTTPException(status_code=403, detail="Invalid API token")
    return credentials.credentials

device = "cuda" if torch.cuda.is_available() else "cpu"

# Cache specialized language engine instances
engines = {
    "vi_a": KokoroVietnamese(device=device, voice="diem_trinh"),
    "vi_b": KokoroVietnamese(device=device, voice="hung_thinh"),
    "en": KPipeline(lang_code='a')
}
en_voices = {"A": "af_heart", "B": "am_michael"}

# Helper function to parse plain text from SRT subtitle content (strip sequence numbers & timestamps)
def parse_srt_to_text(srt_content: str) -> str:
    lines = srt_content.splitlines()
    clean_lines = []
    for line in lines:
        line = line.strip()
        # Skip line numbers and timestamp lines (e.g. 00:00:11,430 --> 00:00:15,770)
        if line.isdigit() or "-->" in line or not line:
            continue
        clean_lines.append(line)
    return " ".join(clean_lines)


class TTSRequest(BaseModel):
    text: str
    lang: str = "vi"   # "vi" or "en"
    role: str = "A"    # "A" or "B"
    speed: float = 1.0 # ⚡ Receive reading speed from Go client (default is 1.0)

@app.post("/v1/audio/speech")
def text_to_speech(req: TTSRequest, token: str = Depends(verify_token)):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text prompt")

    try:
        # 1. Route AI Engine theo ngôn ngữ mục tiêu
        if req.lang == "en":
            pipeline = engines["en"]
            active_voice = en_voices["A"] if req.role == "A" else en_voices["B"]
            
            # 🚀 pass req.speed into pipeline of Kokoro English
            generator = pipeline(text, voice=active_voice, speed=req.speed)
            chunks = [audio for _, _, audio in generator if audio is not None]
            if not chunks:
                raise Exception("EN TTS rendering failed")
            speech = np.concatenate(chunks)
        else:
            engine = engines["vi_a"] if req.role == "A" else engines["vi_b"]
            
            # 🚀 pass req.speed into engine.synthesize() of Kokoro Vietnamese
            speech, _ = engine.synthesize(text, speed=req.speed)
            if speech is None or len(speech) == 0:
                raise Exception("Failed to generate audio sample data")

        # 2. Peak Normalization
        peak = np.max(np.abs(speech))
        if peak > 0:
            speech = speech * (0.95 / peak)

        # 3. Package 24kHz PCM_16 WAV binary response
        wav_io = io.BytesIO()
        sf.write(wav_io, speech, 24000, subtype='PCM_16', format='WAV')
        wav_io.seek(0)
        return StreamingResponse(wav_io, media_type="audio/wav")

    except Exception as e:
        print(f"❌ Error rendering single line TTS '{text[:20]}...': {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/v1/utils/subsync")
async def sync_subtitle(
    target_sub: UploadFile = File(...),
    reference_file: UploadFile = File(...),
    ref_type: str = Form(...), # "sub" or "audio"
    token: str = Depends(verify_token)
):
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "target.srt")
            # Determine reference extension
            ext = "srt" if ref_type == "sub" else "aac"
            ref_path = os.path.join(temp_dir, f"reference.{ext}")
            out_path = os.path.join(temp_dir, "synced.srt")
            
            # Save incoming payloads from Go Client
            with open(target_path, "wb") as f:
                shutil.copyfileobj(target_sub.file, f)
            with open(ref_path, "wb") as f:
                shutil.copyfileobj(reference_file.file, f)
            
            # Execute ffsubsync
            cmd = ["ffsubsync", ref_path, "-i", target_path, "-o", out_path]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
            
            if result.returncode != 0:
                print(f"❌ ffsubsync error: {result.stderr}")
                raise HTTPException(status_code=500, detail=f"FFsubsync Error: {result.stderr}")
            
            # Stream synchronized SRT file back to Go Client
            with open(out_path, "rb") as f:
                synced_content = f.read()
                
            return StreamingResponse(io.BytesIO(synced_content), media_type="text/plain")
            
    except Exception as e:
        print(f"❌ Subsync Exception: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok"}