from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

import httpx
from docx import Document
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from vision import ARTIFACTS_DIR, PROJECT_ROOT, ModelBundle, load_model, predict_image

MAX_UPLOAD_BYTES = 4 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
SAMPLE_MANIFEST_PATH = PROJECT_ROOT / "deployment_samples" / "samples.json"
SAMPLE_IMAGE_DIR = PROJECT_ROOT / "deployment_samples" / "images"
WEB_DIR = PROJECT_ROOT / "web"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

app = FastAPI(
    title="금속 표면 검사 교육 앱",
    description="KolektorSDD를 사용한 정상/불량 분류 교육용 웹앱",
    version="1.0.0",
)


class ReportRequest(BaseModel):
    label: Literal["normal", "defect"]
    defect_score: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    model_version: str = Field(max_length=80)
    product_name: str = Field(default="", max_length=200)
    notes: str = Field(default="", max_length=2000)


class ReportExportRequest(ReportRequest):
    draft: str = Field(min_length=1, max_length=12000)
    source: Literal["practice", "gemini"] = "practice"


class GeminiServiceError(Exception):
    def __init__(self, status_code: int, public_message: str) -> None:
        super().__init__(public_message)
        self.status_code = status_code
        self.public_message = public_message


def get_model() -> ModelBundle:
    if not (ARTIFACTS_DIR / "model.joblib").is_file():
        raise HTTPException(
            status_code=503,
            detail="학습 모델이 없습니다. 먼저 `python train.py`를 실행하세요.",
        )
    return _load_model_cached()


@lru_cache(maxsize=1)
def _load_model_cached() -> ModelBundle:
    return load_model()


def decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="JPG, PNG, WEBP 이미지 파일만 사용할 수 있습니다.",
                )
            if opened.width * opened.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="이미지 해상도가 너무 큽니다. 2천만 픽셀 이하로 줄여 주세요.",
                )
            opened.load()
            return ImageOps.exif_transpose(opened).convert("L")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(
            status_code=400, detail="이미지를 읽을 수 없습니다. 파일을 확인해 주세요."
        ) from None


async def read_upload(file: UploadFile) -> Image.Image:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail="업로드 파일은 4 MB 이하만 허용됩니다."
        )
    if not content:
        raise HTTPException(status_code=400, detail="빈 파일은 검사할 수 없습니다.")
    return decode_image(content)


def read_samples() -> list[dict[str, object]]:
    if not SAMPLE_MANIFEST_PATH.is_file():
        return []
    manifest = json.loads(SAMPLE_MANIFEST_PATH.read_text(encoding="utf-8"))
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        raise ValueError("고정 시험 샘플 manifest 형식이 올바르지 않습니다.")
    return samples


def find_sample(sample_id: str) -> dict[str, object]:
    for sample in read_samples():
        if sample.get("id") == sample_id:
            return sample
    raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")


def sample_image_path(sample: dict[str, object]) -> Path:
    relative_path = sample.get("image_path")
    if not isinstance(relative_path, str):
        raise ValueError("시험 샘플 이미지 경로가 올바르지 않습니다.")
    path = (PROJECT_ROOT / "deployment_samples" / relative_path).resolve()
    if not path.is_relative_to(SAMPLE_IMAGE_DIR.resolve()):
        raise ValueError("시험 샘플 경로가 허용된 폴더 밖을 가리킵니다.")
    return path


def build_gemini_payload(request: ReportRequest) -> dict[str, object]:
    label = "불량" if request.label == "defect" else "정상"
    text = (
        "제조 현장 교육용 이미지 검사 결과를 바탕으로 간결한 한국어 보고서 초안을 작성하세요. "
        "검사 결과와 사용자가 제공한 제품명/메모만 근거로 삼고, 근거 없는 원인·조치·품질 보증을 "
        "추가하지 마세요. 이 결과는 교육용 모델의 추정임을 분명히 밝히세요.\n"
        f"판정: {label}\n"
        f"불량 모델 점수(0~1, 보정 확률 아님): {request.defect_score:.4f}\n"
        f"판정 임계값: {request.threshold:.4f}\n"
        f"모델 규격: {request.model_version}\n"
        f"제품명: {request.product_name or '(미입력)'}\n"
        f"사용자 메모: {request.notes or '(미입력)'}"
    )
    return {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "입력된 검사 결과·제품명·메모만 사용해 초안을 작성합니다. "
                        "이미지나 추가 자료를 추정하지 않습니다. 분류기 점수를 "
                        "정확도나 보정된 실제 불량 확률로 표현하지 마세요."
                    )
                }
            ]
        },
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {"maxOutputTokens": 700},
    }


async def call_gemini(
    request: ReportRequest,
    api_key: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    if not api_key or len(api_key) > 512 or "\r" in api_key or "\n" in api_key:
        raise GeminiServiceError(400, "Gemini API 키 입력을 확인해 주세요.")
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(25.0), transport=transport
        ) as client:
            response = await client.post(
                GEMINI_URL,
                headers={"x-goog-api-key": api_key},
                json=build_gemini_payload(request),
            )
    except httpx.TimeoutException as error:
        raise GeminiServiceError(
            504, "Gemini 응답 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요."
        ) from None
    except httpx.RequestError as error:
        raise GeminiServiceError(
            502, "Gemini 서비스에 연결하지 못했습니다. 네트워크를 확인해 주세요."
        ) from None

    if response.status_code != 200:
        if response.status_code in (401, 403):
            raise GeminiServiceError(
                502, "Gemini 인증에 실패했습니다. 키와 프로젝트 설정을 확인해 주세요."
            )
        if response.status_code == 429:
            raise GeminiServiceError(
                429, "Gemini 요청 한도에 도달했습니다. AI Studio 한도를 확인해 주세요."
            )
        raise GeminiServiceError(
            502, "Gemini가 초안을 생성하지 못했습니다. 잠시 후 다시 시도해 주세요."
        )

    try:
        data = response.json()
        parts = data["candidates"][0]["content"]["parts"]
        draft = "\n".join(
            part["text"] for part in parts if isinstance(part.get("text"), str)
        ).strip()
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise GeminiServiceError(
            502, "Gemini 응답을 읽을 수 없습니다. 초안을 다시 생성해 주세요."
        ) from None
    if not draft:
        raise GeminiServiceError(
            502, "Gemini에서 사용할 수 있는 초안을 받지 못했습니다."
        )
    return draft


def create_practice_draft(request: ReportRequest) -> str:
    label = "불량" if request.label == "defect" else "정상"
    product = request.product_name.strip() or "미기재"
    notes = request.notes.strip() or "없음"
    return (
        "[연습용 초안 — 실제 AI 생성 결과가 아닙니다]\n\n"
        f"제품명: {product}\n"
        f"검사 판정: {label}\n"
        f"불량 모델 점수(0~1, 보정 확률 아님): {request.defect_score:.4f} "
        f"(판정 임계값 {request.threshold:.4f})\n"
        f"모델 규격: {request.model_version}\n"
        f"검사 메모: {notes}\n\n"
        "본 내용은 KolektorSDD 금속 표면 데이터로 학습한 교육용 모델의 추정 결과입니다. "
        "모델 점수는 보정된 실제 불량 확률이 아닙니다. "
        "임의 제품의 품질을 보증하거나 생산 판정을 대체하지 않으며, 실제 품질 판단은 "
        "담당자의 별도 확인이 필요합니다."
    )


def make_docx(request: ReportExportRequest) -> io.BytesIO:
    document = Document()
    document.add_heading("금속 표면 이미지 검사 보고서", 0)
    source_label = (
        "Gemini 실제 생성 결과(사용자 검토·수정본)"
        if request.source == "gemini"
        else "연습용 초안(실제 AI 생성 결과 아님)"
    )
    document.add_paragraph(f"초안 유형: {source_label}")
    document.add_paragraph(
        f"제품명: {request.product_name.strip() or '미기재'}"
    )
    document.add_paragraph(
        f"모델 판정: {'불량' if request.label == 'defect' else '정상'}"
    )
    document.add_paragraph(
        f"불량 모델 점수(0~1): {request.defect_score:.4f}"
    )
    document.add_paragraph(f"판정 임계값: {request.threshold:.4f}")
    document.add_paragraph(f"모델 규격: {request.model_version}")
    document.add_heading("검토된 보고서 초안", level=1)
    for line in request.draft.splitlines():
        document.add_paragraph(line)
    if request.notes.strip():
        document.add_heading("검사 메모", level=1)
        document.add_paragraph(request.notes.strip())
    document.add_paragraph(
        "교육용 모델 결과이며, 임의 제품의 품질 보증 또는 생산 판정으로 사용할 수 없습니다."
    )
    document.add_paragraph("모델 점수는 보정된 실제 불량 확률이 아닙니다.")
    output = io.BytesIO()
    document.save(output)
    output.seek(0)
    return output


@app.get("/api/status")
def status() -> dict[str, object]:
    model_path = ARTIFACTS_DIR / "model.joblib"
    if not model_path.is_file():
        return {
            "model_ready": False,
            "message": "모델이 없습니다. 먼저 `python train.py`를 실행하세요.",
            "metrics": None,
        }
    bundle = get_model()
    evaluation_path = ARTIFACTS_DIR / "evaluation.json"
    evaluation = (
        json.loads(evaluation_path.read_text(encoding="utf-8"))
        if evaluation_path.is_file()
        else None
    )
    return {
        "model_ready": True,
        "model_version": bundle.version,
        "threshold": bundle.threshold,
        "metrics": evaluation.get("test") if evaluation else None,
        "notice": "KolektorSDD 기반 교육용 모델이며 임의 제품의 품질을 보증하지 않습니다.",
    }


@app.post("/api/predict")
async def predict_upload(
    file: Annotated[UploadFile, File()],
    bundle: Annotated[ModelBundle, Depends(get_model)],
) -> dict[str, object]:
    image = await read_upload(file)
    result = predict_image(image, bundle)
    result["ground_truth"] = None
    return result


@app.get("/api/samples")
def list_samples() -> dict[str, object]:
    return {
        "samples": [
            {"id": sample["id"], "name": f"고정 시험 샘플 {index}"}
            for index, sample in enumerate(read_samples(), start=1)
        ]
    }


@app.get("/api/samples/{sample_id}/image")
def sample_image(sample_id: str) -> FileResponse:
    sample = find_sample(sample_id)
    path = sample_image_path(sample)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="시험 샘플 이미지가 없습니다.")
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/samples/{sample_id}/predict")
def predict_sample(
    sample_id: str,
    bundle: Annotated[ModelBundle, Depends(get_model)],
) -> dict[str, object]:
    sample = find_sample(sample_id)
    path = sample_image_path(sample)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="시험 샘플 이미지가 없습니다.")
    image = decode_image(path.read_bytes())
    result = predict_image(image, bundle)
    ground_truth = sample.get("ground_truth")
    if ground_truth not in (0, 1):
        raise ValueError("시험 샘플 정답 형식이 올바르지 않습니다.")
    result["ground_truth"] = int(ground_truth)
    return result


@app.post("/api/reports/practice")
def practice_report(request: ReportRequest) -> dict[str, str]:
    return {"source": "practice", "draft": create_practice_draft(request)}


@app.post("/api/reports/gemini")
async def gemini_report(
    request: ReportRequest,
    x_gemini_api_key: Annotated[str | None, Header(alias="X-Gemini-Api-Key")] = None,
) -> dict[str, str]:
    if not x_gemini_api_key:
        raise HTTPException(
            status_code=400, detail="실제 AI 초안에는 Gemini API 키가 필요합니다."
        )
    try:
        draft = await call_gemini(request, x_gemini_api_key)
    except GeminiServiceError as error:
        raise HTTPException(
            status_code=error.status_code, detail=error.public_message
        ) from None
    return {"source": "gemini", "draft": draft}


@app.post("/api/reports/docx")
def export_docx(request: ReportExportRequest) -> StreamingResponse:
    output = make_docx(request)
    filename = quote("검사보고서.docx")
    return StreamingResponse(
        output,
        media_type=(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
        headers={
            "Content-Disposition": (
                f'attachment; filename="inspection-report.docx"; filename*=UTF-8\'\'{filename}'
            ),
            "Cache-Control": "no-store",
        },
    )


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
