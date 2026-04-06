import json
from unittest.mock import patch, MagicMock

import fitz
import pytest
from fastapi.testclient import TestClient

from app.database import init_db
from app.main import app
from app.models import AnalysisResult, CompareResult


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr("app.database.settings.DATABASE_PATH", db_path)
    monkeypatch.setattr("app.config.settings.DATABASE_PATH", db_path)
    init_db()


@pytest.fixture
def client():
    return TestClient(app)


MOCK_RESULT = AnalysisResult(
    overall_score=80,
    summary="Great match",
    requirements=[],
    skill_gaps=["React"],
    strengths=["Python"],
    resume_suggestions=["Add metrics"],
    rewrite_suggestions=[],
)


@patch("app.main.run_analysis", return_value=MOCK_RESULT)
def test_analyze_with_text(mock_run, client):
    response = client.post(
        "/analyze",
        data={"job_description": "Need Python developer with 3 years exp", "resume_text": "I have 5 years Python experience"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["overall_score"] == 80


@patch("app.main.run_analysis", return_value=MOCK_RESULT)
def test_analyze_with_pdf(mock_run, client):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Resume content here", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()

    response = client.post(
        "/analyze",
        data={"job_description": "Need Python developer with experience"},
        files={"resume_file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200
    assert response.json()["overall_score"] == 80


@patch("app.main.scrape_job_posting", return_value="We need a Python developer with 5 years experience and AWS skills")
@patch("app.main.run_analysis", return_value=MOCK_RESULT)
def test_analyze_with_job_url(mock_run, mock_scrape, client):
    response = client.post(
        "/analyze",
        data={"job_url": "https://example.com/jobs/123", "resume_text": "5 years Python experience"},
    )
    assert response.status_code == 200
    assert response.json()["overall_score"] == 80
    mock_scrape.assert_called_once_with("https://example.com/jobs/123")


def test_analyze_missing_resume(client):
    response = client.post(
        "/analyze",
        data={"job_description": "Need Python developer with experience"},
    )
    assert response.status_code == 400


def test_analyze_short_jd(client):
    response = client.post(
        "/analyze",
        data={"job_description": "short", "resume_text": "My resume text here"},
    )
    assert response.status_code == 400


def test_analyze_no_jd_no_url(client):
    response = client.post(
        "/analyze",
        data={"resume_text": "My resume text here"},
    )
    assert response.status_code == 400


@patch("app.main.run_analysis", return_value=MOCK_RESULT)
def test_list_analyses(mock_run, client):
    client.post(
        "/analyze",
        data={"job_description": "Need Python developer with experience", "resume_text": "5 years Python"},
    )
    response = client.get("/analyses")
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 1
    assert items[0]["overall_score"] == 80


@patch("app.main.run_analysis", return_value=MOCK_RESULT)
def test_get_analysis(mock_run, client):
    res = client.post(
        "/analyze",
        data={"job_description": "Need Python developer with experience", "resume_text": "5 years Python"},
    )
    analysis_id = res.json()["id"]
    response = client.get(f"/analyses/{analysis_id}")
    assert response.status_code == 200
    assert response.json()["id"] == analysis_id


def test_get_analysis_not_found(client):
    response = client.get("/analyses/nonexistent-id")
    assert response.status_code == 404


@patch("app.main.run_analysis", return_value=MOCK_RESULT)
def test_delete_analysis(mock_run, client):
    res = client.post(
        "/analyze",
        data={"job_description": "Need Python developer with experience", "resume_text": "5 years Python"},
    )
    analysis_id = res.json()["id"]
    response = client.delete(f"/analyses/{analysis_id}")
    assert response.status_code == 200
    response = client.get(f"/analyses/{analysis_id}")
    assert response.status_code == 404


def test_delete_analysis_not_found(client):
    response = client.delete("/analyses/nonexistent-id")
    assert response.status_code == 404


def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Job Match Ranker" in response.text


def test_stream_endpoint_exists(client):
    response = client.post(
        "/analyze/stream",
        data={"resume_text": "test resume content here"},
    )
    assert response.status_code in [200, 400]


# --- Compare endpoint tests ---

@patch("app.main.run_analysis", return_value=MOCK_RESULT)
def test_compare_with_text(mock_run, client):
    jobs = json.dumps([
        {"title": "Job A", "description": "Need Python developer with 3 years exp"},
        {"title": "Job B", "description": "Need Java developer with 5 years exp"},
    ])
    response = client.post(
        "/compare",
        data={"job_descriptions": jobs, "resume_text": "5 years Python experience"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "id" in data
    assert "jobs" in data
    assert len(data["jobs"]) == 2
    assert data["jobs"][0]["overall_score"] >= data["jobs"][1]["overall_score"]
    assert data["jobs"][0]["job_title"] in ["Job A", "Job B"]
    assert "resume_summary" in data


@patch("app.main.run_analysis", return_value=MOCK_RESULT)
def test_compare_list_and_get(mock_run, client):
    jobs = json.dumps([
        {"title": "Job A", "description": "Need Python developer with 3 years exp"},
    ])
    res = client.post(
        "/compare",
        data={"job_descriptions": jobs, "resume_text": "5 years Python experience"},
    )
    assert res.status_code == 200
    comp_id = res.json()["id"]

    list_res = client.get("/comparisons")
    assert list_res.status_code == 200
    items = list_res.json()
    assert len(items) == 1
    assert items[0]["id"] == comp_id

    get_res = client.get(f"/comparisons/{comp_id}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == comp_id


def test_compare_missing_resume(client):
    jobs = json.dumps([{"title": "Job A", "description": "Need Python dev with experience"}])
    response = client.post(
        "/compare",
        data={"job_descriptions": jobs},
    )
    assert response.status_code == 400


def test_compare_empty_jobs(client):
    response = client.post(
        "/compare",
        data={"job_descriptions": "[]", "resume_text": "5 years Python experience"},
    )
    assert response.status_code == 400


@patch("app.main.run_analysis", side_effect=Exception("LLM error"))
def test_compare_partial_failure(mock_run, client):
    """One job failing should not kill the whole comparison."""
    jobs = json.dumps([
        {"title": "Job A", "description": "Need Python developer with 3 years exp"},
    ])
    response = client.post(
        "/compare",
        data={"job_descriptions": jobs, "resume_text": "5 years Python experience"},
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["jobs"]) == 1
    assert data["jobs"][0]["error"] is not None


def test_compare_invalid_json(client):
    response = client.post(
        "/compare",
        data={"job_descriptions": "not valid json", "resume_text": "5 years Python"},
    )
    assert response.status_code == 400


def test_get_comparison_not_found(client):
    response = client.get("/comparisons/nonexistent-id")
    assert response.status_code == 404


def test_compare_stream_endpoint_exists(client):
    jobs = json.dumps([{"title": "Job A", "description": "Need Python developer with 3 years exp"}])
    response = client.post(
        "/compare/stream",
        data={"resume_text": "test resume content here", "job_descriptions": jobs},
    )
    assert response.status_code == 200
