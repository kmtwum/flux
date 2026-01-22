# FLUX API

REST API for FLUX image generation and editing using FastAPI.

## Features

- **Text-to-Image Generation** - Generate high-quality images from text prompts using `FLUX.1 [dev]`
- **Image Editing** - Edit existing images with text instructions using `FLUX.1 Kontext [dev]`
- **Docker Support** - GPU-accelerated containerized deployment
- **Model Caching** - Efficient singleton model loading for fast subsequent requests

## Quick Start

### Option 1: Docker (Recommended)

1. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env and add your HuggingFace token
   ```

2. **Build and run**
   ```bash
   docker compose up --build
   ```

3. **Access the API**
   - API: http://localhost:8000
   - Docs: http://localhost:8000/docs

### Option 2: Local Development

1. **Install dependencies**
   ```bash
   pip install -e ".[all]"
   pip install fastapi uvicorn[standard]
   ```

2. **Set HuggingFace token**
   ```bash
   export HF_TOKEN=your_token_here
   ```

3. **Run the API**
   ```bash
   python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```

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
  "num_steps": 50,
  "guidance": 2.5,
  "seed": 42
}
```

### Image Editing
```bash
POST /generate/image-edit
```

**Request Body:**
```json
{
  "prompt": "Replace the background with a beautiful beach scene",
  "image": "<base64_encoded_image>",
  "aspect_ratio": "16:9",
  "num_steps": 30,
  "guidance": 2.5,
  "seed": 42
}
```

### Response Format
```json
{
  "image": "<base64_encoded_jpeg>",
  "seed": 42,
  "inference_time": 12.5,
  "request_id": "uuid-string"
}
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `FLUX_API_HOST` | API host address | `0.0.0.0` |
| `FLUX_API_PORT` | API port | `8000` |
| `FLUX_PRELOAD_MODELS` | Preload models on startup | `false` |
| `HF_TOKEN` | HuggingFace access token | Required |
| `BFL_API_KEY` | BFL API key for usage tracking | Optional |

## Requirements

- Python 3.10+
- CUDA-capable GPU with 24GB+ VRAM (recommended)
- HuggingFace account with access to gated models

## License

See the main [README.md](README.md) for licensing information about FLUX models.
