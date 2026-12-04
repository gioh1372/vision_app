from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import numpy as np
import pytest
from docx import Document
from PIL import Image

import app as app_module
from app import (
    GeminiServiceError,
    ReportRequest,
    call_gemini,
)
from vision import ModelBundle


class FixedEstimator:
    def __init__(self, defect_score: float = 0.8) -> None:
        self.defect_score = defect_score
        self.received_features = None

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        self.received_features = features
        return np.array([[1.0 - self.defect_score, self.defect_score]])


class LocalASGIClient:
    def __init__(self) -> None:
        self.transport = httpx.ASGITransport(app=app_module.app)

    def post(self, path: str, **kwargs: object) -> httpx.Response:
        async def send() -> httpx.Response:
            async with httpx.AsyncClient(
                transport=self.transport, base_url="http://testserver"
            ) as client:
                return await client.post(path, **kwargs)

        return asyncio.run(send())


@pytest.fixture
def client() -> Iterator[LocalASGIClient]:
    bundle = ModelBundle(
        estimator=FixedEstimator(),
        threshold=0.5,
        version="hog-brightness-v1",
    )
    app_module.app.dependency_overrides[app_module.get_model] = lambda: bundle
    try:
        yield LocalASGIClient()
    finally:
        app_module.app.dependency_overrides.clear()


def jpeg_bytes() -> bytes:
    image = Image.new("RGB", (32, 64), color=(80, 90, 100))
    output = io.BytesIO()
    image.save(output, format="JPEG")
    return output.getvalue()


def report_payload() -> dict[str, object]:
    return {
        "label": "defect",
        "defect_score": 0.8,
        "threshold": 0.5,
        "model_version": "hog-brightness-v1",
        "product_name": "연습 제품",
        "notes": "표면을 육안으로 재확인",
    }


def test_upload_prediction_returns_actual_model_result_without_ground_truth(
    client: LocalASGIClient,
) -> None:
    response = client.post(
        "/api/predict",
        files={"file": ("sample.jpg", jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["label"] == "defect"
    assert result["defect_score"] == pytest.approx(0.8)
    assert result["ground_truth"] is None


def test_upload_rejects_non_image_payload(client: LocalASGIClient) -> None:
    response = client.post(
        "/api/predict",
        files={"file": ("fake.jpg", b"not an image", "image/jpeg")},
    )

    assert response.status_code == 400
    assert "이미지를 읽을 수 없습니다" in response.json()["detail"]


def test_upload_rejects_oversized_file(client: LocalASGIClient) -> None:
    response = client.post(
        "/api/predict",
        files={"file": ("large.jpg", b"x" * (4 * 1024 * 1024 + 1), "image/jpeg")},
    )

    assert response.status_code == 413


def test_practice_draft_is_explicitly_not_gemini(client: LocalASGIClient) -> None:
    response = client.post("/api/reports/practice", json=report_payload())

    assert response.status_code == 200
    assert response.json()["source"] == "practice"
    assert "실제 AI 생성 결과가 아닙니다" in response.json()["draft"]
    assert "불량 모델 점수(0~1, 보정 확률 아님): 0.8000" in response.json()["draft"]
    assert "80.0%" not in response.json()["draft"]


def test_docx_exports_reviewed_text_without_api_key(client: LocalASGIClient) -> None:
    key = "test-key-must-never-be-in-report"
    response = client.post(
        "/api/reports/docx",
        json={
            **report_payload(),
            "draft": "사용자가 확인한 보고서 내용",
            "source": "gemini",
            "api_key": key,
        },
    )

    assert response.status_code == 200
    document = Document(io.BytesIO(response.content))
    content = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "사용자가 확인한 보고서 내용" in content
    assert "Gemini 실제 생성 결과" in content
    assert "불량 모델 점수(0~1): 0.8000" in content
    assert "보정된 실제 불량 확률이 아닙니다" in content
    assert key not in content


def test_gemini_request_contains_text_fields_only_and_key_is_header() -> None:
    seen: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["api_key_header"] = request.headers.get("x-goog-api-key")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "실제 Gemini 초안"}]}}
                ]
            },
        )

    draft = asyncio.run(
        call_gemini(
            ReportRequest(**report_payload()),
            "user-entered-key",
            transport=httpx.MockTransport(handler),
        )
    )

    payload = seen["body"]
    assert draft == "실제 Gemini 초안"
    assert seen["api_key_header"] == "user-entered-key"
    assert "user-entered-key" not in json.dumps(payload)
    assert set(payload) == {"systemInstruction", "contents", "generationConfig"}
    prompt = payload["contents"][0]["parts"][0]["text"]
    assert "연습 제품" in prompt
    assert "표면을 육안으로 재확인" in prompt
    assert "image" not in prompt.lower()
    assert "mask" not in prompt.lower()


def test_gemini_failure_message_does_not_expose_key() -> None:
    api_key = "private-user-api-key"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"invalid key {api_key}")

    with pytest.raises(GeminiServiceError) as raised:
        asyncio.run(
            call_gemini(
                ReportRequest(**report_payload()),
                api_key,
                transport=httpx.MockTransport(handler),
            )
        )

    assert "invalid key" not in str(raised.value)
    assert api_key not in str(raised.value)


def test_gemini_http_failure_is_not_returned_as_a_draft(
    client: LocalASGIClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*args: object, **kwargs: object) -> str:
        raise GeminiServiceError(502, "Gemini 초안 생성이 실패했습니다.")

    monkeypatch.setattr(app_module, "call_gemini", fail)
    response = client.post(
        "/api/reports/gemini",
        headers={"X-Gemini-Api-Key": "private-key"},
        json=report_payload(),
    )

    assert response.status_code == 502
    assert "draft" not in response.json()
    assert "private-key" not in response.text


def test_frontend_does_not_persist_key_and_stops_camera_tracks() -> None:
    source = (Path(__file__).parents[1] / "web" / "app.js").read_text(
        encoding="utf-8"
    )

    assert "localStorage" not in source
    assert "sessionStorage" not in source
    assert "track.stop()" in source
    assert 'window.addEventListener("beforeunload", stopCamera)' in source
    assert "cameraGeneration" in source
