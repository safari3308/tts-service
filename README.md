# Kokoro Distributed TTS Engine (`tts-service`)

A high-performance FastAPI service hosting the **Kokoro-TTS** neural voice synthesis engine and automatic subtitle timing synchronization (`ffsubsync`).

## Features

- 🎙️ **Multi-Language Neural Voice Synthesis**: Supports Vietnamese (`diem_trinh`, `hung_thinh`) and English (`af_heart`, `am_michael`) voice models.
- ⚡ **Multi-Threaded Concurrency**: Optimized FastAPI threadpool execution for parallel client processing.
- 🔄 **Subtitle Timing Sync**: Integrated `ffsubsync` endpoint for automatically synchronizing subtitles with reference audio or subtitle tracks.
- 🔒 **Token-Based Authentication**: Secure Bearer Token validation.

## API Endpoints

### 1. `POST /v1/audio/speech`
Synthesizes a single dialogue line into 24kHz 16-bit PCM WAV audio.

**Headers:**
- `Authorization: Bearer <API_TOKEN>`

**Request Body:**
```json
{
  "text": "Hello everyone",
  "lang": "vi",
  "role": "A"
}
```

| Field  | Type   | Description                                          | Default |
|--------|--------|------------------------------------------------------|---------|
| `text` | string | The text content to convert into speech              | —       |
| `lang` | string | Target language (`vi` for Vietnamese, `en` for English) | `vi` |
| `role` | string | Voice role (`A` = Primary/Female, `B` = Secondary/Male) | `A`  |

### 2. `POST /v1/utils/subsync`
Synchronizes a target subtitle file (`.srt`) with a reference audio (`.aac`) or subtitle (`.srt`) track.

**Form Data:**
- `target_sub`: SRT file upload
- `reference_file`: Audio/Sub file upload
- `ref_type`: `"audio"` or `"sub"`

## Direct run

```bash
pip install -r requirements.txt
set API_TOKEN=my_super_secret_token_123
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

## Docker Deployment

Build and run with GPU acceleration:

```bash
docker build -t kokoro-tts-gpu .
// docker build --build-arg CACHE_BUST=$(date +%s) -t kokoro-tts-gpu .

docker run -d --name tts-secure-service --gpus all -p 8000:8000 -e API_TOKEN=my_super_secret_token_123 --restart unless-stopped kokoro-tts-gpu
```

## Environment Variables

| Variable    | Description                        | Default                       |
|-------------|------------------------------------|-------------------------------|
| `API_TOKEN` | Bearer token for API authentication | `my_super_secret_token_123`  |

## API Specification

The full OpenAPI 3.0 specification is available in [openapi.yaml](openapi.yaml).

## License

[MIT](LICENSE)