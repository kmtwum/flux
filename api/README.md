# FLUX API

REST API for FLUX image generation using FastAPI and HuggingFace Diffusers.

## Features

- **Text-to-Image Generation** - Generate images using FLUX.1 [schnell] or [dev]
- **Memory Efficient** - Uses diffusers CPU offload to run on 16GB+ VRAM
- **Docker Support** - GPU-accelerated containerized deployment
- **Model Selection** - Switch between fast (schnell) and quality (dev) models

## Quick Start

### Option 1: Docker (Recommended)

1. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env - add HF_TOKEN if using flux-dev
   ```

2. **Build and run**
   ```bash
   docker compose up --build
   ```

3. **Access the API**
   - API: http://localhost:8001
   - Docs: http://localhost:8001/docs

### Option 2: Local Development

1. **Install dependencies**
   ```bash
   pip install -e ".[all]"
   ```

2. **Set environment variables**
   ```bash
   export HF_TOKEN=your_token_here  # Required for flux-dev
   export FLUX_MODEL=schnell  # or "dev"
   export FLUX_OFFLOAD=true
   ```

3. **Run the API**
   ```bash
   python -m uvicorn api.main:app --host 0.0.0.0 --port 8001
   ```

## Models

| Model | Steps | Speed | License | VRAM (w/ offload) |
|-------|-------|-------|---------|-------------------|
| `flux-schnell` | 4 | Fast (~10s) | Apache 2.0 | ~12GB |
| `flux-dev` | 28 | Slower (~60s) | Non-Commercial | ~16GB |

## API Endpoints

### Health Check
```bash
GET /health
```

### List Models
```bash
GET /models
```

### Text-to-Image
```bash
POST /generate/text-to-image
```

**Request Body:**
```json
{
  "prompt": "A majestic lion in a golden savanna at sunset",
  "width": 1024,
  "height": 768,
  "num_steps": 4,
  "guidance": 3.5,
  "seed": 42,
  "model": "flux-schnell"
}
```

### Response Format
```json
{
  "image": "<base64_encoded_png>",
  "seed": 42,
  "inference_time": 12.5,
  "request_id": "uuid-string",
  "model": "flux-schnell"
}
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `FLUX_API_HOST` | API host address | `0.0.0.0` |
| `FLUX_API_PORT` | API port | `8001` |
| `FLUX_MODEL` | Default model: `schnell` or `dev` | `schnell` |
| `FLUX_DEVICE` | Device: `auto`, `cuda`, `cpu`, `mps` | `auto` |
| `FLUX_OFFLOAD` | Enable CPU offload (recommended) | `true` |
| `FLUX_PRELOAD_MODELS` | Preload on startup | `false` |
| `HF_TOKEN` | HuggingFace token (required for dev) | - |

## Requirements

- Python 3.10+
- **With offload**: 16GB+ VRAM (A10, RTX 3090/4090, etc.)
- **Without offload**: 24GB+ VRAM (A100, H100, etc.)
- HuggingFace account (for flux-dev)

## Notes

- **Image editing (Kontext)** is not yet available in diffusers. Use the BFL API for this feature.
- **CPU mode** is extremely slow and not recommended for production.

## License

See the main [README.md](../README.md) for licensing information about FLUX models.
