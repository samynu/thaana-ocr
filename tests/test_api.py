import io
import threading
import time

from fastapi.testclient import TestClient
from PIL import Image

from thaana_ocr.api import create_app


TOKEN = "test-token"


class FakePipeline:
    def __init__(self):
        self.ocr = type("OCR", (), {"max_new_tokens": 2048})()
        self.calls = []
        self.gate = None
        self.started = None

    def process(self, path):
        self.calls.append((path, self.ocr.max_new_tokens))
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            self.gate.wait(2)
        return {
            "text": "ދިވެހި",
            "language": "dv",
            "script": "Thaana",
            "direction": "rtl",
            "regions": [{
                "region_id": "page",
                "label": "page",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "confidence": 1.0,
                "column_id": "page",
                "reading_order": 0,
                "text": "ދިވެހި",
            }],
            "tables": [],
            "warnings": ["layout placeholder"],
        }


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _client(pipeline=None) -> tuple[TestClient, FakePipeline]:
    pipeline = pipeline or FakePipeline()
    return TestClient(create_app(pipeline, TOKEN)), pipeline


def test_health_is_open_and_returns_a_request_id():
    client, _pipeline = _client()

    response = client.get("/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-request-id"]


def test_transcription_requires_the_bearer_token():
    client, pipeline = _client()

    missing = client.post("/v1/transcriptions", files={"image": ("page.png", _png(), "image/png")})
    wrong = client.post(
        "/v1/transcriptions",
        headers={"Authorization": "Bearer wrong"},
        files={"image": ("page.png", _png(), "image/png")},
    )

    assert missing.status_code == 401
    assert missing.json()["code"] == "unauthorized"
    assert wrong.status_code == 401
    assert pipeline.calls == []


def _wait(client, job_id: str, headers: dict) -> dict:
    body = {}
    for _ in range(50):
        response = client.get(f"/v1/transcriptions/{job_id}", headers=headers)
        assert response.status_code == 200
        body = response.json()
        if body["status"] != "running":
            return body
        time.sleep(0.02)
    return body


def test_transcription_returns_the_page_text():
    client, pipeline = _client()
    headers = {"Authorization": f"Bearer {TOKEN}", "X-Request-Id": "req-1"}

    accepted = client.post(
        "/v1/transcriptions",
        headers=headers,
        files={"image": ("scan.png", _png(), "image/png")},
        data={"max_new_tokens": "32"},
    )

    assert accepted.status_code == 202
    assert accepted.headers["location"].endswith(f"/v1/transcriptions/{accepted.json()['id']}")
    body = _wait(client, accepted.json()["id"], headers)
    assert body["status"] == "succeeded"
    assert body["text"] == "ދިވެހި"
    assert body["language"] == "dv"
    assert body["script"] == "Thaana"
    assert body["direction"] == "rtl"
    assert body["filename"] == "scan.png"
    assert body["regions"][0]["text"] == "ދިވެހި"
    assert body["tables"] == []
    assert body["warnings"] == ["layout placeholder"]
    assert "source_image" not in body
    assert pipeline.calls[0][1] == 32
    assert pipeline.ocr.max_new_tokens == 2048


def test_missing_or_unreadable_image_is_rejected():
    client, _pipeline = _client()
    headers = {"Authorization": f"Bearer {TOKEN}"}

    missing = client.post("/v1/transcriptions", headers=headers)
    broken = client.post(
        "/v1/transcriptions",
        headers=headers,
        files={"image": ("page.png", b"not-an-image", "image/png")},
    )
    tokens = client.post(
        "/v1/transcriptions",
        headers=headers,
        files={"image": ("page.png", _png(), "image/png")},
        data={"max_new_tokens": "0"},
    )

    assert missing.status_code == 422
    assert missing.json()["code"] == "invalid_image"
    assert broken.status_code == 422
    assert broken.json() == {"code": "invalid_image", "message": "The image could not be read."}
    assert tokens.status_code == 422
    assert tokens.json()["code"] == "invalid_max_new_tokens"


def test_a_second_transcription_is_busy_while_the_gpu_is_in_use():
    pipeline = FakePipeline()
    pipeline.started = threading.Event()
    pipeline.gate = threading.Event()
    client, _pipeline = _client(pipeline)
    headers = {"Authorization": f"Bearer {TOKEN}"}

    accepted = client.post(
        "/v1/transcriptions",
        headers=headers,
        files={"image": ("page.png", _png(), "image/png")},
    )
    assert accepted.status_code == 202
    assert pipeline.started.wait(2)
    second = client.post(
        "/v1/transcriptions",
        headers=headers,
        files={"image": ("page.png", _png(), "image/png")},
    )
    pipeline.gate.set()

    assert second.status_code == 503
    assert second.json()["code"] == "busy"
    assert second.headers["retry-after"] == "30"
    assert _wait(client, accepted.json()["id"], headers)["status"] == "succeeded"


def test_unknown_transcription_is_not_found():
    client, _pipeline = _client()

    response = client.get(
        "/v1/transcriptions/missing",
        headers={"Authorization": f"Bearer {TOKEN}"},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "not_found"
