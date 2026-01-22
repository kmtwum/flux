"""
FLUX API - FastAPI REST API for FLUX image generation and editing.

Provides endpoints for:
- Text-to-Image generation (FLUX.1 [dev])
- Image editing with Kontext (FLUX.1 Kontext [dev])
"""

import base64
import io
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import torch
from einops import rearrange
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import ExifTags, Image
from pydantic import BaseModel, Field

# FLUX imports
from flux.sampling import denoise, get_noise, get_schedule, prepare, prepare_kontext, unpack
from flux.util import configs, embed_watermark, load_ae, load_clip, load_flow_model, load_t5


# =============================================================================
# Configuration & Models
# =============================================================================

# Environment configuration
FLUX_DEVICE = os.getenv("FLUX_DEVICE", "auto")  # "auto", "cuda", "cpu", "mps"
FLUX_OFFLOAD = os.getenv("FLUX_OFFLOAD", "false").lower() == "true"


class ModelType(str, Enum):
    """Available FLUX models."""
    FLUX_DEV = "flux-dev"
    FLUX_DEV_KONTEXT = "flux-dev-kontext"


@dataclass
class ModelCache:
    """Singleton cache for loaded models."""
    t5: object = None
    clip: object = None
    flow_model: dict = None  # model_name -> model
    ae: dict = None  # model_name -> autoencoder
    device: torch.device = None
    offload: bool = False
    
    def __post_init__(self):
        self.flow_model = {}
        self.ae = {}


# Global model cache
_model_cache: Optional[ModelCache] = None


def get_device() -> torch.device:
    """Get the device based on configuration."""
    if FLUX_DEVICE == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(FLUX_DEVICE)


def load_models(model_name: str) -> ModelCache:
    """Load all required models for the given model type."""
    global _model_cache
    
    if _model_cache is None:
        device = get_device()
        offload = FLUX_OFFLOAD
        print(f"Initializing model cache on device: {device}, offload: {offload}")
        _model_cache = ModelCache(device=device, offload=offload)
    
    # For offload mode, load text encoders to GPU but flow model and AE to CPU
    te_device = _model_cache.device
    model_device = "cpu" if _model_cache.offload else _model_cache.device
    
    # Load shared models (T5 and CLIP) if not already loaded
    if _model_cache.t5 is None:
        print("Loading T5 encoder...")
        _model_cache.t5 = load_t5(te_device, max_length=512)
    
    if _model_cache.clip is None:
        print("Loading CLIP encoder...")
        _model_cache.clip = load_clip(te_device)
    
    # Load flow model for specific model type if not cached
    if model_name not in _model_cache.flow_model:
        print(f"Loading flow model: {model_name} (device: {model_device})")
        _model_cache.flow_model[model_name] = load_flow_model(model_name, device=model_device)
    
    # Load autoencoder for specific model type if not cached
    if model_name not in _model_cache.ae:
        print(f"Loading autoencoder for: {model_name} (device: {model_device})")
        _model_cache.ae[model_name] = load_ae(model_name, device=model_device)
    
    return _model_cache


# =============================================================================
# Request/Response Models
# =============================================================================

class TextToImageRequest(BaseModel):
    """Request model for text-to-image generation."""
    prompt: str = Field(..., description="Text prompt for image generation")
    width: int = Field(default=1024, ge=256, le=2048, description="Image width (multiple of 16)")
    height: int = Field(default=1024, ge=256, le=2048, description="Image height (multiple of 16)")
    num_steps: int = Field(default=50, ge=1, le=100, description="Number of sampling steps")
    guidance: float = Field(default=2.5, ge=0.0, le=20.0, description="Guidance scale")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")
    
    class Config:
        json_schema_extra = {
            "example": {
                "prompt": "A majestic lion in a golden savanna at sunset, photorealistic",
                "width": 1024,
                "height": 768,
                "num_steps": 50,
                "guidance": 2.5,
                "seed": 42
            }
        }


class ImageEditRequest(BaseModel):
    """Request model for image editing with Kontext."""
    prompt: str = Field(..., description="Edit instruction prompt")
    image: str = Field(..., description="Base64 encoded input image (JPEG/PNG/WebP)")
    aspect_ratio: Optional[str] = Field(default=None, description="Target aspect ratio (e.g., '16:9', '1:1')")
    num_steps: int = Field(default=30, ge=1, le=100, description="Number of sampling steps")
    guidance: float = Field(default=2.5, ge=0.0, le=20.0, description="Guidance scale")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")
    
    class Config:
        json_schema_extra = {
            "example": {
                "prompt": "Replace the background with a beautiful beach scene",
                "image": "<base64_encoded_image>",
                "aspect_ratio": "16:9",
                "num_steps": 30,
                "guidance": 2.5,
                "seed": 42
            }
        }


class GenerationResponse(BaseModel):
    """Response model for image generation."""
    image: str = Field(..., description="Base64 encoded generated image (JPEG)")
    seed: int = Field(..., description="Seed used for generation")
    inference_time: float = Field(..., description="Inference time in seconds")
    request_id: str = Field(..., description="Unique request identifier")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    device: str
    models_loaded: dict


class ModelsResponse(BaseModel):
    """Available models response."""
    models: list[dict]


# =============================================================================
# Image Utilities
# =============================================================================

def decode_base64_image(base64_string: str) -> Image.Image:
    """Decode a base64 string to a PIL Image."""
    # Remove data URL prefix if present
    if "," in base64_string:
        base64_string = base64_string.split(",", 1)[1]
    
    try:
        image_data = base64.b64decode(base64_string)
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        return image
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {str(e)}")


def encode_image_to_base64(image: Image.Image, format: str = "JPEG", quality: int = 95) -> str:
    """Encode a PIL Image to base64 string."""
    buffer = io.BytesIO()
    
    # Add EXIF metadata
    exif_data = Image.Exif()
    exif_data[ExifTags.Base.Software] = "AI generated;flux"
    exif_data[ExifTags.Base.Make] = "Black Forest Labs"
    
    image.save(buffer, format=format, exif=exif_data, quality=quality, subsampling=0)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    """Convert a tensor to PIL Image."""
    x = x.clamp(-1, 1)
    x = embed_watermark(x.float())
    x = rearrange(x[0], "c h w -> h w c")
    return Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())


# =============================================================================
# Inference Functions
# =============================================================================

@torch.inference_mode()
def generate_text_to_image(request: TextToImageRequest) -> tuple[Image.Image, int]:
    """Generate an image from text prompt."""
    model_name = ModelType.FLUX_DEV.value
    cache = load_models(model_name)
    
    # Normalize dimensions to multiples of 16
    height = 16 * (request.height // 16)
    width = 16 * (request.width // 16)
    
    # Get or generate seed
    rng = torch.Generator(device="cpu")
    seed = request.seed if request.seed is not None else rng.seed()
    
    # Prepare input noise
    x = get_noise(
        1,
        height,
        width,
        device=cache.device,
        dtype=torch.bfloat16,
        seed=seed,
    )
    
    # Prepare text embeddings
    inp = prepare(cache.t5, cache.clip, x, prompt=request.prompt)
    
    # Get sampling schedule
    timesteps = get_schedule(request.num_steps, inp["img"].shape[1], shift=True)
    
    # Offload: move flow model to GPU for inference
    if cache.offload:
        cache.flow_model[model_name] = cache.flow_model[model_name].to(cache.device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Denoise
    x = denoise(
        cache.flow_model[model_name],
        **inp,
        timesteps=timesteps,
        guidance=request.guidance,
    )
    
    # Offload: move flow model back to CPU, load AE to GPU
    if cache.offload:
        cache.flow_model[model_name] = cache.flow_model[model_name].cpu()
        cache.ae[model_name].decoder.to(cache.device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Decode latents to pixel space
    x = unpack(x.float(), height, width)
    with torch.autocast(device_type=cache.device.type, dtype=torch.bfloat16):
        x = cache.ae[model_name].decode(x)
    
    # Offload: move AE back to CPU
    if cache.offload:
        cache.ae[model_name].decoder.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    return tensor_to_pil(x), seed


@torch.inference_mode()
def generate_image_edit(request: ImageEditRequest, input_image: Image.Image) -> tuple[Image.Image, int]:
    """Edit an image using Kontext."""
    from flux.util import aspect_ratio_to_height_width, PREFERED_KONTEXT_RESOLUTIONS
    
    model_name = ModelType.FLUX_DEV_KONTEXT.value
    cache = load_models(model_name)
    
    # Get or generate seed
    rng = torch.Generator(device="cpu")
    seed = request.seed if request.seed is not None else rng.seed()
    
    # Parse aspect ratio
    target_width, target_height = None, None
    if request.aspect_ratio:
        target_width, target_height = aspect_ratio_to_height_width(request.aspect_ratio)
    
    # Process input image - adapted from prepare_kontext
    img_cond = input_image.convert("RGB")
    orig_width, orig_height = img_cond.size
    aspect_ratio = orig_width / orig_height
    
    # Find closest preferred resolution
    _, width, height = min(
        (abs(aspect_ratio - w / h), w, h) 
        for w, h in PREFERED_KONTEXT_RESOLUTIONS
    )
    width = 2 * int(width / 16)
    height = 2 * int(height / 16)
    
    # Resize and encode
    img_cond = img_cond.resize((8 * width, 8 * height), Image.Resampling.LANCZOS)
    img_cond_np = np.array(img_cond)
    img_cond_tensor = torch.from_numpy(img_cond_np).float() / 127.5 - 1.0
    img_cond_tensor = rearrange(img_cond_tensor, "h w c -> 1 c h w")
    
    # Offload: move AE encoder to GPU for encoding
    if cache.offload:
        cache.ae[model_name].encoder.to(cache.device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    with torch.no_grad():
        img_cond_encoded = cache.ae[model_name].encode(img_cond_tensor.to(cache.device))
    
    # Offload: move AE encoder back to CPU
    if cache.offload:
        cache.ae[model_name].encoder.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    img_cond_encoded = img_cond_encoded.to(torch.bfloat16)
    img_cond_encoded = rearrange(img_cond_encoded, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    
    # Image conditioning IDs
    img_cond_ids = torch.zeros(height // 2, width // 2, 3)
    img_cond_ids[..., 0] = 1
    img_cond_ids[..., 1] = img_cond_ids[..., 1] + torch.arange(height // 2)[:, None]
    img_cond_ids[..., 2] = img_cond_ids[..., 2] + torch.arange(width // 2)[None, :]
    img_cond_ids = rearrange(img_cond_ids, "h w c -> 1 (h w) c")
    
    # Set target dimensions
    if target_width is None:
        target_width = 8 * width
    if target_height is None:
        target_height = 8 * height
    
    # Generate noise
    x = get_noise(
        1,
        target_height,
        target_width,
        device=cache.device,
        dtype=torch.bfloat16,
        seed=seed,
    )
    
    # Prepare text embeddings
    inp = prepare(cache.t5, cache.clip, x, prompt=request.prompt)
    inp["img_cond_seq"] = img_cond_encoded
    inp["img_cond_seq_ids"] = img_cond_ids.to(cache.device)
    
    # Get sampling schedule
    timesteps = get_schedule(request.num_steps, inp["img"].shape[1], shift=True)
    
    # Offload: move flow model to GPU for inference
    if cache.offload:
        cache.flow_model[model_name] = cache.flow_model[model_name].to(cache.device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Denoise
    x = denoise(
        cache.flow_model[model_name],
        **inp,
        timesteps=timesteps,
        guidance=request.guidance,
    )
    
    # Offload: move flow model back to CPU, load AE decoder to GPU
    if cache.offload:
        cache.flow_model[model_name] = cache.flow_model[model_name].cpu()
        cache.ae[model_name].decoder.to(cache.device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Decode latents to pixel space
    x = unpack(x.float(), target_height, target_width)
    with torch.autocast(device_type=cache.device.type, dtype=torch.bfloat16):
        x = cache.ae[model_name].decode(x)
    
    # Offload: move AE decoder back to CPU
    if cache.offload:
        cache.ae[model_name].decoder.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    return tensor_to_pil(x), seed


# =============================================================================
# FastAPI Application
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    # Startup: optionally preload models
    preload = os.getenv("FLUX_PRELOAD_MODELS", "false").lower() == "true"
    if preload:
        print("Preloading models...")
        load_models(ModelType.FLUX_DEV.value)
        load_models(ModelType.FLUX_DEV_KONTEXT.value)
        print("Models preloaded successfully!")
    yield
    # Shutdown: cleanup
    global _model_cache
    _model_cache = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="FLUX API",
    description="REST API for FLUX image generation and editing by Black Forest Labs",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check API health and loaded models status."""
    global _model_cache
    
    device = str(get_device())
    models_loaded = {}
    
    if _model_cache is not None:
        models_loaded = {
            "t5": _model_cache.t5 is not None,
            "clip": _model_cache.clip is not None,
            "flow_models": list(_model_cache.flow_model.keys()),
            "autoencoders": list(_model_cache.ae.keys()),
        }
    
    return HealthResponse(
        status="healthy",
        device=device,
        models_loaded=models_loaded,
    )


@app.get("/models", response_model=ModelsResponse, tags=["System"])
async def list_models():
    """List available FLUX models."""
    models = [
        {
            "id": ModelType.FLUX_DEV.value,
            "name": "FLUX.1 [dev]",
            "description": "High quality text-to-image generation",
            "type": "text-to-image",
            "default_steps": 50,
            "default_guidance": 2.5,
        },
        {
            "id": ModelType.FLUX_DEV_KONTEXT.value,
            "name": "FLUX.1 Kontext [dev]",
            "description": "Image editing with text instructions",
            "type": "image-editing",
            "default_steps": 30,
            "default_guidance": 2.5,
        },
    ]
    return ModelsResponse(models=models)


@app.post("/generate/text-to-image", response_model=GenerationResponse, tags=["Generation"])
async def text_to_image(request: TextToImageRequest):
    """
    Generate an image from a text prompt using FLUX.1 [dev].
    
    Returns a base64 encoded JPEG image.
    """
    request_id = str(uuid.uuid4())
    
    try:
        t0 = time.perf_counter()
        image, seed = generate_text_to_image(request)
        t1 = time.perf_counter()
        
        image_base64 = encode_image_to_base64(image)
        
        return GenerationResponse(
            image=image_base64,
            seed=seed,
            inference_time=round(t1 - t0, 2),
            request_id=request_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/generate/image-edit", response_model=GenerationResponse, tags=["Generation"])
async def image_edit(request: ImageEditRequest):
    """
    Edit an image using FLUX.1 Kontext [dev].
    
    Provide a base64 encoded input image and an edit instruction.
    Returns a base64 encoded JPEG image.
    """
    request_id = str(uuid.uuid4())
    
    # Decode input image
    input_image = decode_base64_image(request.image)
    
    try:
        t0 = time.perf_counter()
        image, seed = generate_image_edit(request, input_image)
        t1 = time.perf_counter()
        
        image_base64 = encode_image_to_base64(image)
        
        return GenerationResponse(
            image=image_base64,
            seed=seed,
            inference_time=round(t1 - t0, 2),
            request_id=request_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Edit failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("FLUX_API_HOST", "0.0.0.0")
    port = int(os.getenv("FLUX_API_PORT", "8000"))
    
    uvicorn.run(app, host=host, port=port)
