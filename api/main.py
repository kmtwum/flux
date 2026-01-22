"""
FLUX API - FastAPI REST API for FLUX image generation and editing.

Uses HuggingFace Diffusers for memory-efficient inference with CPU offloading.

Provides endpoints for:
- Text-to-Image generation (FLUX.1 [dev] or FLUX.1 [schnell])
- Image editing with Kontext (FLUX.1 Kontext [dev])
"""

import base64
import io
import os
import time
import uuid
from contextlib import asynccontextmanager
from enum import Enum
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field


# =============================================================================
# Configuration
# =============================================================================

# Environment configuration
FLUX_DEVICE = os.getenv("FLUX_DEVICE", "auto")  # "auto", "cuda", "cpu", "mps"
FLUX_OFFLOAD = os.getenv("FLUX_OFFLOAD", "true").lower() == "true"  # Default to True for memory safety
FLUX_MODEL = os.getenv("FLUX_MODEL", "schnell")  # "schnell" or "dev"


class ModelType(str, Enum):
    """Available FLUX models."""
    FLUX_SCHNELL = "flux-schnell"
    FLUX_DEV = "flux-dev"


def get_device() -> str:
    """Get the device based on configuration."""
    if FLUX_DEVICE == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return FLUX_DEVICE


# Global pipeline cache
_pipeline = None
_current_model = None


def get_pipeline(model_type: str = None):
    """Get or create the FLUX pipeline with memory optimizations."""
    global _pipeline, _current_model
    
    if model_type is None:
        model_type = f"flux-{FLUX_MODEL}"
    
    # Return cached pipeline if same model
    if _pipeline is not None and _current_model == model_type:
        return _pipeline
    
    # Clear existing pipeline
    if _pipeline is not None:
        del _pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    print(f"Loading FLUX pipeline: {model_type}")
    
    # Import diffusers
    from diffusers import FluxPipeline
    
    # Map model type to HuggingFace repo
    model_map = {
        "flux-schnell": "black-forest-labs/FLUX.1-schnell",
        "flux-dev": "black-forest-labs/FLUX.1-dev",
    }
    
    model_id = model_map.get(model_type)
    if model_id is None:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Load pipeline with bfloat16 for memory efficiency
    print(f"Loading from {model_id}...")
    _pipeline = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    )
    
    device = get_device()
    
    # Apply memory optimizations based on device
    if device == "cuda" and FLUX_OFFLOAD:
        print("Enabling CPU offload for memory efficiency...")
        _pipeline.enable_model_cpu_offload()
    elif device == "cuda":
        print("Moving pipeline to CUDA...")
        _pipeline = _pipeline.to("cuda")
    elif device == "cpu":
        print("Running on CPU (this will be slow)...")
        # Pipeline stays on CPU by default
    
    _current_model = model_type
    print(f"Pipeline ready: {model_type}")
    
    return _pipeline


# =============================================================================
# Request/Response Models
# =============================================================================

class TextToImageRequest(BaseModel):
    """Request model for text-to-image generation."""
    prompt: str = Field(..., description="Text prompt for image generation")
    width: int = Field(default=1024, ge=256, le=2048, description="Image width (multiple of 16)")
    height: int = Field(default=1024, ge=256, le=2048, description="Image height (multiple of 16)")
    num_steps: int = Field(default=None, ge=1, le=100, description="Number of sampling steps (default: 4 for schnell, 28 for dev)")
    guidance: float = Field(default=3.5, ge=0.0, le=20.0, description="Guidance scale")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")
    model: Optional[str] = Field(default=None, description="Model to use: 'flux-schnell' or 'flux-dev'")
    
    class Config:
        json_schema_extra = {
            "example": {
                "prompt": "A majestic lion in a golden savanna at sunset, photorealistic",
                "width": 1024,
                "height": 768,
                "num_steps": 4,
                "guidance": 3.5,
                "seed": 42
            }
        }


class GenerationResponse(BaseModel):
    """Response model for image generation."""
    image: str = Field(..., description="Base64 encoded generated image (PNG)")
    seed: int = Field(..., description="Seed used for generation")
    inference_time: float = Field(..., description="Inference time in seconds")
    request_id: str = Field(..., description="Unique request identifier")
    model: str = Field(..., description="Model used for generation")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    device: str
    offload_enabled: bool
    model_loaded: Optional[str]


class ModelsResponse(BaseModel):
    """Available models response."""
    models: list[dict]


# =============================================================================
# Image Utilities
# =============================================================================

def encode_image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """Encode a PIL Image to base64 string."""
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# =============================================================================
# Inference Functions
# =============================================================================

def generate_text_to_image(request: TextToImageRequest) -> tuple[Image.Image, int, str]:
    """Generate an image from text prompt using diffusers."""
    # Determine model
    model_type = request.model or f"flux-{FLUX_MODEL}"
    
    # Get pipeline
    pipe = get_pipeline(model_type)
    
    # Determine default steps based on model
    if request.num_steps is None:
        num_steps = 4 if "schnell" in model_type else 28
    else:
        num_steps = request.num_steps
    
    # Normalize dimensions to multiples of 16
    height = 16 * (request.height // 16)
    width = 16 * (request.width // 16)
    
    # Get or generate seed
    seed = request.seed if request.seed is not None else torch.randint(0, 2**32, (1,)).item()
    generator = torch.Generator("cpu").manual_seed(seed)
    
    # Generate image
    result = pipe(
        prompt=request.prompt,
        height=height,
        width=width,
        num_inference_steps=num_steps,
        guidance_scale=request.guidance,
        generator=generator,
        output_type="pil",
    )
    
    return result.images[0], seed, model_type


# =============================================================================
# FastAPI Application
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    # Startup: optionally preload pipeline
    preload = os.getenv("FLUX_PRELOAD_MODELS", "false").lower() == "true"
    if preload:
        print("Preloading pipeline...")
        get_pipeline()
        print("Pipeline preloaded successfully!")
    yield
    # Shutdown: cleanup
    global _pipeline
    _pipeline = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="FLUX API",
    description="REST API for FLUX image generation using HuggingFace Diffusers",
    version="2.0.0",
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
    global _pipeline, _current_model
    
    return HealthResponse(
        status="healthy",
        device=get_device(),
        offload_enabled=FLUX_OFFLOAD,
        model_loaded=_current_model,
    )


@app.get("/models", response_model=ModelsResponse, tags=["System"])
async def list_models():
    """List available FLUX models."""
    models = [
        {
            "id": ModelType.FLUX_SCHNELL.value,
            "name": "FLUX.1 [schnell]",
            "description": "Fast text-to-image generation (4 steps)",
            "type": "text-to-image",
            "default_steps": 4,
            "default_guidance": 3.5,
            "license": "Apache 2.0",
        },
        {
            "id": ModelType.FLUX_DEV.value,
            "name": "FLUX.1 [dev]",
            "description": "High quality text-to-image generation (28 steps)",
            "type": "text-to-image",
            "default_steps": 28,
            "default_guidance": 3.5,
            "license": "Non-Commercial",
        },
    ]
    return ModelsResponse(models=models)


@app.post("/generate/text-to-image", response_model=GenerationResponse, tags=["Generation"])
async def text_to_image(request: TextToImageRequest):
    """
    Generate an image from a text prompt using FLUX.
    
    Returns a base64 encoded PNG image.
    """
    request_id = str(uuid.uuid4())
    
    try:
        t0 = time.perf_counter()
        image, seed, model_used = generate_text_to_image(request)
        t1 = time.perf_counter()
        
        image_base64 = encode_image_to_base64(image)
        
        return GenerationResponse(
            image=image_base64,
            seed=seed,
            inference_time=round(t1 - t0, 2),
            request_id=request_id,
            model=model_used,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("FLUX_API_HOST", "0.0.0.0")
    port = int(os.getenv("FLUX_API_PORT", "8001"))
    
    uvicorn.run(app, host=host, port=port)
