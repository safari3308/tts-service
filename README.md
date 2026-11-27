# Kokoro Distributed TTS Engine (`tts-service`)

A dual-protocol (**HTTP/REST** + **gRPC**) Python service hosting the **Kokoro-TTS** neural voice synthesis engine (Vietnamese & English) and asynchronous subtitle timing synchronization (`ffsubsync`).

Both protocols run in a single process on a shared `asyncio` event loop so loaded GPU/ONNX models are never duplicated in memory.

---

## Architecture

```text
tts-service/
├── proto/tts/v1/tts.proto          # Shared Protobuf contract (Python server & Go client)
├── src/tts_service/
│   ├── config.py                   # Typed env configuration (pydantic-settings)
│   ├── logging_config.py           # Structured logging
│   ├── domain/                     # Transport-agnostic models & exceptions
│   ├── services/
│   │   ├── tts.py                  # Kokoro engine registry, normalization, WAV/PCM encoding
│   │   └── subsync.py              # Non-blocking async ffsubsync runner with timeout
│   ├── transport/
│   │   ├── http/                   # FastAPI app, routes, Bearer auth, health probes
│   │   └── grpc/                   # grpc.aio server, Bearer interceptor, health & reflection
│   └── main.py                     # Unified HTTP (:8000) + gRPC (:50051) entrypoint
├── tests/                          # Unit & integration tests (HTTP + gRPC)
├── app.py                          # Backwards-compatible ASGI shim (`uvicorn app:app`)
├── openapi.yaml                    # OpenAPI 3.0.3 specification
└── Makefile                        # Proto codegen (Python & Go), test, run targets
```

---

## Features

- **Dual-Protocol Serving**: HTTP/REST (`:8000`) and gRPC (`:50051`) share the same loaded Kokoro models in RAM/VRAM.
- **Multi-Language Neural TTS**: Vietnamese (`duc_duy`, `hung_thinh`) and English (`af_heart`, `am_michael`), configurable via environment variables.
- **Bounded Concurrency**: Async semaphores + worker threads keep the event loop responsive and prevent GPU OOM under load.
- **Non-Blocking Subtitle Sync**: `ffsubsync` executes via `asyncio.create_subprocess_exec` with configurable timeout and cleanup.
- **Streaming & Unary gRPC**: Unary `Synthesize` / `SyncSubtitle`, server-streaming `SynthesizeStream` (raw `pcm_s16le`), and client-streaming `SyncSubtitleStream` for large audio files.
- **Timing-Safe Authentication**: Constant-time `Bearer <API_TOKEN>` validation across both HTTP and gRPC.
- **Health & Introspection**: HTTP `/health`, `/healthz`, `/readyz` + standard `grpc.health.v1.Health` and gRPC Server Reflection.

---

## HTTP/REST API Specification

Base URL: `http://localhost:8000`  
Full OpenAPI 3.0.3 schema: [openapi.yaml](openapi.yaml)

### Authentication
All `/v1/*` endpoints require:
```http
Authorization: Bearer <API_TOKEN>
```
Health endpoints (`/health`, `/healthz`, `/readyz`) are unauthenticated.

### 1. `POST /v1/audio/speech`
Synthesizes a dialogue line into a 24kHz 16-bit mono PCM WAV stream.

**Request Body (`application/json`):**
```json
{
  "text": "Xin chào mọi người",
  "lang": "vi",
  "role": "A",
  "speed": 1.0
}
```

| Field   | Type   | Constraints         | Default | Description                                        |
|---------|--------|---------------------|---------|----------------------------------------------------|
| `text`  | string | non-empty           | —       | Text content to synthesize                         |
| `lang`  | string | `"vi"` \| `"en"`    | `"vi"`  | Target language                                    |
| `role`  | string | `"A"` \| `"B"`      | `"A"`   | Voice preset (`A` = primary, `B` = secondary)      |
| `speed` | float  | `0.25 <= x <= 4.0`  | `1.0`   | Reading speed multiplier                           |

**Response:**
- `200 OK` (`Content-Type: audio/wav`) with binary WAV body.
- Response headers: `X-Audio-Sample-Rate: 24000`, `X-Audio-Duration-Seconds: <float>`.
- Error codes: `400` (invalid input), `403` (unauthorized), `503` (engines loading), `500` (synthesis failure).

### 2. `POST /v1/utils/subsync`
Synchronizes a target `.srt` file against a reference `.srt` or `.aac` file using `ffsubsync`.

**Request (`multipart/form-data`):**
| Field            | Type   | Required | Description                                |
|------------------|--------|----------|--------------------------------------------|
| `target_sub`     | file   | Yes      | Target `.srt` subtitle file                |
| `reference_file` | file   | Yes      | Reference `.srt` or `.aac` file            |
| `ref_type`       | string | Yes      | `"sub"` or `"audio"`                       |

**Response:**
- `200 OK` (`Content-Type: text/plain`) with synchronized `.srt` bytes.
- Error codes: `400` (empty upload / invalid `ref_type`), `403` (unauthorized), `500` (`ffsubsync` failure/timeout).

### 3. Health & Readiness Endpoints
- `GET /v1/info` → `200 {"engine": "kokoro", "model": "kokoro-v1", "sample_rate": 24000, "native_sample_rate": 24000, "voices": {...}}` (unauthenticated metadata)
- `GET /health` / `GET /healthz` → `200 {"status": "ok"}` (liveness)
- `GET /readyz` → `200 {"status": "ready", "engines_loaded": true}` or `503 {"status": "not_ready", "engines_loaded": false}`

---

## gRPC API Specification

Address: `localhost:50051` (HTTP/2 plaintext; terminate TLS at reverse proxy/mesh if exposed externally)  
Contract: [proto/tts/v1/tts.proto](proto/tts/v1/tts.proto)  
Service: `tts.v1.TTSService`  
Default max message size: `100 MB` (configurable via `GRPC_MAX_MESSAGE_MB`).

### Authentication
Pass the Bearer token in gRPC metadata:
```text
authorization: Bearer <API_TOKEN>
```
Standard health (`grpc.health.v1.Health`) and reflection (`grpc.reflection.v1alpha.ServerReflection`) RPCs bypass authentication.

### RPC Methods

| RPC | Type | Request | Response | Description |
|-----|------|---------|----------|-------------|
| `GetInfo` | Unary (public) | `GetInfoRequest` | `GetInfoResponse` | Returns `engine`, `model`, `sample_rate`, `native_sample_rate`, and `voices`. |
| `Synthesize` | Unary | `SynthesizeRequest` | `SynthesizeResponse` | Returns complete 24kHz PCM_16 WAV bytes (`audio_wav`), `sample_rate`, and `duration_seconds`. |
| `SynthesizeStream` | Server-streaming | `SynthesizeRequest` | `stream AudioChunk` | Streams raw 24kHz `pcm_s16le` mono chunks (`pcm_data`, `sample_rate`, `is_final`). |
| `SyncSubtitle` | Unary | `SyncSubtitleRequest` | `SyncSubtitleResponse` | Synchronizes `target_srt` against `reference_data` in a single request (up to `GRPC_MAX_MESSAGE_MB`). |
| `SyncSubtitleStream` | Client-streaming | `stream SyncSubtitleChunk` | `SyncSubtitleResponse` | Streams `metadata` (`ref_type`) first, followed by `target_srt_chunk` and `reference_chunk` frames for large files. |

### Enum Reference
- `Language`: `LANGUAGE_UNSPECIFIED` (defaults to VI), `LANGUAGE_VI`, `LANGUAGE_EN`
- `VoiceRole`: `VOICE_ROLE_UNSPECIFIED` (defaults to A), `VOICE_ROLE_A`, `VOICE_ROLE_B`
- `ReferenceType`: `REFERENCE_TYPE_SUB`, `REFERENCE_TYPE_AUDIO`
- `SynthesizeRequest.speed`: `0` defaults to `1.0`; valid range `[0.25, 4.0]`.

### gRPC Status Code Mapping
- `UNAUTHENTICATED`: Missing or invalid `authorization` metadata
- `INVALID_ARGUMENT`: Empty text/files, invalid `speed`, or missing `ref_type`
- `UNAVAILABLE`: TTS engines not loaded yet
- `INTERNAL`: Model synthesis failure or `ffsubsync` error/timeout

### Quick Test with `grpcurl`
```bash
# List services via reflection
grpcurl -plaintext localhost:50051 list

# Health check
grpcurl -plaintext localhost:50051 grpc.health.v1.Health/Check

# Synthesize speech
grpcurl -plaintext \
  -H "authorization: Bearer my_super_secret_token_123" \
  -d '{"text":"Hello from gRPC","lang":"LANGUAGE_EN","role":"VOICE_ROLE_A","speed":1.0}' \
  localhost:50051 tts.v1.TTSService/Synthesize
```

---

## Migrating a Go Client (`go-dubber`)

### 1. Generate Go Stubs
Install `protoc-gen-go` and `protoc-gen-go-grpc`, then generate stubs directly into your `go-dubber` repository:

```bash
make proto-go GO_OUT_DIR=/path/to/go-dubber/internal/gen
```

### 2. Connect & Call from Go
```go
package main

import (
	"context"
	"os"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"

	ttsv1 "your-module/internal/gen/tts/v1"
)

func main() {
	maxMsgSize := 100 * 1024 * 1024 // 100 MB (match GRPC_MAX_MESSAGE_MB)
	conn, err := grpc.NewClient(
		"localhost:50051",
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(maxMsgSize),
			grpc.MaxCallSendMsgSize(maxMsgSize),
		),
	)
	if err != nil {
		panic(err)
	}
	defer conn.Close()

	client := ttsv1.NewTTSServiceClient(conn)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	ctx = metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "+os.Getenv("API_TOKEN"))

	resp, err := client.Synthesize(ctx, &ttsv1.SynthesizeRequest{
		Text:  "Xin chào từ Go gRPC",
		Lang:  ttsv1.Language_LANGUAGE_VI,
		Role:  ttsv1.VoiceRole_VOICE_ROLE_A,
		Speed: 1.0,
	})
	if err != nil {
		panic(err)
	}
	_ = os.WriteFile("out.wav", resp.GetAudioWav(), 0o644)
}
```

---

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run both HTTP (:8000) and gRPC (:50051)
API_TOKEN=my_super_secret_token_123 make run
# or
./start.sh

# Run HTTP-only with auto-reload (backwards-compatible)
make run-http

# Regenerate Python gRPC stubs after editing proto/tts/v1/tts.proto
make proto-python

# Run test suite
make test
```

---

## Docker Deployment

```bash
docker build -t kokoro-tts-gpu .
# Force refresh of GitHub-hosted Vietnamese packages:
# docker build --build-arg CACHE_BUST=$(date +%s) -t kokoro-tts-gpu .

docker run -d \
  --name tts-secure-service \
  --gpus all \
  -p 8000:8000 \
  -p 50051:50051 \
  -e API_TOKEN=my_super_secret_token_123 \
  --restart unless-stopped \
  kokoro-tts-gpu
```

---

## Environment Variables

| Variable                  | Default                     | Description                                              |
|---------------------------|-----------------------------|----------------------------------------------------------|
| `API_TOKEN`               | `my_super_secret_token_123` | Bearer token for HTTP and gRPC auth (override in prod)   |
| `HTTP_HOST`               | `0.0.0.0`                   | HTTP bind host                                           |
| `HTTP_PORT`               | `8000`                      | HTTP bind port                                           |
| `GRPC_HOST`               | `0.0.0.0`                   | gRPC bind host                                           |
| `GRPC_PORT`               | `50051`                     | gRPC bind port                                           |
| `ENABLE_HTTP`             | `true`                      | Enable FastAPI HTTP server                               |
| `ENABLE_GRPC`             | `true`                      | Enable gRPC server                                       |
| `GRPC_REFLECTION`         | `true`                      | Enable gRPC Server Reflection                            |
| `GRPC_MAX_MESSAGE_MB`     | `100`                       | Max gRPC send/receive message size in MB                 |
| `DEVICE`                  | `auto`                      | `auto`, `cuda`, or `cpu`                                 |
| `SAMPLE_RATE`             | `24000`                     | Output audio sample rate in Hz                           |
| `PEAK_TARGET`             | `0.95`                      | Peak normalization target `(0.0, 1.0]`                   |
| `MAX_CONCURRENT_TTS`      | `2`                         | Max concurrent TTS synthesis tasks                       |
| `MAX_CONCURRENT_SUBSYNC`  | `2`                         | Max concurrent `ffsubsync` processes                     |
| `SUBSYNC_TIMEOUT_SECONDS` | `300.0`                     | Timeout per `ffsubsync` invocation in seconds            |
| `VI_VOICE_A`              | `duc_duy`                   | Vietnamese voice for role `A`                            |
| `VI_VOICE_B`              | `hung_thinh`                | Vietnamese voice for role `B`                            |
| `EN_VOICE_A`              | `af_heart`                  | English voice for role `A`                               |
| `EN_VOICE_B`              | `am_michael`                | English voice for role `B`                               |
| `LOG_LEVEL`               | `INFO`                      | `DEBUG`, `INFO`, `WARNING`, or `ERROR`                   |

---

## License

[MIT](LICENSE)
