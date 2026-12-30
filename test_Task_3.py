import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from Task_2 import app, client


test_client = TestClient(app)

def make_mock_completion(content: str, prompt_tokens: int = 200, completion_tokens: int = 80):
    """Helper to mimic Groq's ChatCompletion response object."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )

# 1. Test: Success
def test_analyze_success():
    valid_payload = json.dumps({
        "candidate_name": "Jane Doe",
        "score": 85,
        "matched_skills": ["Python", "FastAPI"],
        "missing_skills": ["Docker"],
        "reasoning": "Strong backend skills in Python and FastAPI.",
    })
    mock_create = AsyncMock(return_value=make_mock_completion(valid_payload))

    with patch.object(client.chat.completions, "create", mock_create):
        res = test_client.post(
            "/analyze",
            data={
                "job_description": "Seeking Python & FastAPI developer with Docker.",
                "resume_text": "Jane Doe. Experienced Python and FastAPI developer.",
            },
        )

    assert res.status_code == 200
    body = res.json()
    assert body["candidate_name"] == "Jane Doe"
    assert body["score"] == 85
    assert body["matched_skills"] == ["Python", "FastAPI"]
    assert "usage" in body

# 2. Test: Invalid JSON on 1st attempt -> Retry -> Success on 2nd attempt
def test_analyze_invalid_json_then_success():
    bad_json = "{invalid_json: true"
    good_json = json.dumps({
        "candidate_name": "Alex Roy",
        "score": 78,
        "matched_skills": ["SQL"],
        "missing_skills": ["AWS"],
        "reasoning": "Good SQL knowledge, needs AWS.",
    })
    mock_create = AsyncMock(
        side_effect=[make_mock_completion(bad_json), make_mock_completion(good_json)]
    )

    with patch.object(client.chat.completions, "create", mock_create):
        res = test_client.post(
            "/analyze",
            data={
                "job_description": "Looking for SQL and AWS engineer.",
                "resume_text": "Alex Roy. Database engineer skilled in SQL.",
            },
        )

    assert res.status_code == 200
    assert res.json()["candidate_name"] == "Alex Roy"
    assert mock_create.call_count == 2  # Verified retry happened once

# 3. Test: Empty file upload -> 422
def test_analyze_empty_file():
    res = test_client.post(
        "/analyze",
        data={"job_description": "Seeking Python developer with API experience."},
        files={"resume_file": ("empty.txt", b"", "text/plain")},
    )
    assert res.status_code == 422
    assert "extract readable text" in res.json()["detail"].lower()

# 4. Test: Wrong file type -> 415
def test_analyze_wrong_file_type():
    res = test_client.post(
        "/analyze",
        data={"job_description": "Seeking Python developer with API experience."},
        files={"resume_file": ("photo.png", b"\x89PNG\r\n", "image/png")},
    )
    assert res.status_code == 415
    assert "unsupported file type" in res.json()["detail"].lower()
