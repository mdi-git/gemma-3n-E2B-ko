# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 mdi-git. Licensed under CC BY-NC-SA 4.0.
"""
FastAPI REST server for the Gemma 3n E2B Korean fine-tuned model.

Run:
    pip install "fastapi" "uvicorn[standard]"
    MODEL_ID=./outputs/gemma3n-e2b-ko-merged python serve_api.py
    # or
    uvicorn serve_api:app --host 0.0.0.0 --port 8000

Docs (Swagger UI):  http://<host>:8000/docs
OpenAPI schema:     http://<host>:8000/openapi.json
ReDoc:              http://<host>:8000/redoc

Env vars:
    MODEL_ID : local merged model dir or HF repo id
               (default: ./outputs/gemma3n-e2b-ko-merged)
    HOST     : bind host (default 0.0.0.0)
    PORT     : bind port (default 8000)
"""
import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import asyncio
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = os.environ.get("MODEL_ID", "/home/youlsa/leaderboard/outputs/gemma3n-e2b-ko-merged")
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

# Loaded model state + a lock to serialize GPU access across requests.
_state: dict = {}
_gpu_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[startup] loading model: {MODEL_ID} on {DEVICE} ({DTYPE})")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=DTYPE, device_map=DEVICE
    )
    model.eval()
    _state["processor"] = processor
    _state["model"] = model
    print(f"[startup] model ready in {time.time() - t0:.1f}s")
    yield
    _state.clear()


app = FastAPI(
    title="Gemma 3n E2B Korean API",
    description=(
        "google/gemma-3n-E2B-it 를 한국어로 QLoRA 파인튜닝한 모델(ION-Communications/gemma-3n-E2B-ko)을 "
        "REST로 호출하는 서버입니다. Swagger UI는 `/docs`, OpenAPI 스키마는 `/openapi.json`."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="사용자 프롬프트", examples=["한국의 수도는 어디인가요? 한 문장으로 답하세요."])
    system: Optional[str] = Field(None, description="(선택) 시스템 지시문. 첫 사용자 메시지 앞에 합쳐집니다.", examples=["너는 친절한 한국어 비서야."])
    max_new_tokens: int = Field(256, ge=1, le=2048, description="생성할 최대 토큰 수")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="샘플링 온도. 0이면 그리디(do_sample 무시)")
    top_p: float = Field(0.95, ge=0.0, le=1.0, description="nucleus 샘플링 확률 질량")
    do_sample: bool = Field(True, description="샘플링 사용 여부. False면 그리디 디코딩")


class GenerateResponse(BaseModel):
    response: str = Field(..., description="모델 생성 결과")
    prompt: str
    model: str
    elapsed_sec: float


class ChatMessage(BaseModel):
    role: str = Field(..., description="user | assistant | system", examples=["user"])
    content: str = Field(..., examples=["다음 문장을 영어로 번역해줘: 오늘 날씨가 정말 좋네요."])


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., description="대화 메시지 목록")
    max_new_tokens: int = Field(256, ge=1, le=2048)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)
    do_sample: bool = Field(True)


class ChatResponse(BaseModel):
    response: str
    model: str
    elapsed_sec: float


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    dtype: str


# --------------------------------------------------------------------------- #
# Inference helpers
# --------------------------------------------------------------------------- #
def _to_processor_messages(messages: List[ChatMessage]) -> list:
    """Convert simple {role, content} messages into the multimodal processor
    format ([{"type": "text", "text": ...}]). A leading/standalone system
    message is merged into the next user turn (Gemma has no system role)."""
    out: list = []
    pending_system = None
    for m in messages:
        if m.role == "system":
            pending_system = (pending_system + "\n\n" + m.content) if pending_system else m.content
            continue
        text = m.content
        if m.role == "user" and pending_system:
            text = f"{pending_system}\n\n{text}"
            pending_system = None
        out.append({"role": m.role, "content": [{"type": "text", "text": text}]})
    if pending_system:  # system with no following user turn
        out.append({"role": "user", "content": [{"type": "text", "text": pending_system}]})
    return out


def _generate(messages: list, max_new_tokens: int, temperature: float, top_p: float, do_sample: bool) -> str:
    processor = _state["processor"]
    model = _state["model"]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)

    gen_kwargs = {"max_new_tokens": max_new_tokens}
    if do_sample and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kwargs.update(do_sample=False)

    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


async def _generate_async(messages: list, **kw) -> str:
    # Serialize GPU access; run blocking generate off the event loop.
    async with _gpu_lock:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: _generate(messages, **kw))


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health():
    return HealthResponse(
        status="ok" if "model" in _state else "loading",
        model=MODEL_ID,
        device=DEVICE,
        dtype=str(DTYPE).replace("torch.", ""),
    )


@app.post("/generate", response_model=GenerateResponse, tags=["inference"])
async def generate(req: GenerateRequest):
    """단일 프롬프트로 텍스트를 생성합니다."""
    if "model" not in _state:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    messages = []
    if req.system:
        messages.append(ChatMessage(role="system", content=req.system))
    messages.append(ChatMessage(role="user", content=req.prompt))
    proc_msgs = _to_processor_messages(messages)
    t0 = time.time()
    try:
        text = await _generate_async(
            proc_msgs,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            do_sample=req.do_sample,
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    return GenerateResponse(response=text, prompt=req.prompt, model=MODEL_ID, elapsed_sec=round(time.time() - t0, 3))


@app.post("/chat", response_model=ChatResponse, tags=["inference"])
async def chat(req: ChatRequest):
    """멀티턴 대화 메시지로 다음 assistant 응답을 생성합니다."""
    if "model" not in _state:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    if not req.messages:
        raise HTTPException(status_code=422, detail="messages must not be empty")
    proc_msgs = _to_processor_messages(req.messages)
    t0 = time.time()
    try:
        text = await _generate_async(
            proc_msgs,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            do_sample=req.do_sample,
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    return ChatResponse(response=text, model=MODEL_ID, elapsed_sec=round(time.time() - t0, 3))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
