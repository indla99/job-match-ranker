import json
from unittest.mock import MagicMock, patch

import pytest

from app.analyzer import run_analysis
from app.tools import execute_tool


def test_execute_tool_extract_requirements():
    result = json.loads(execute_tool("extract_requirements", {
        "job_description": "Requirements:\n- 3+ years Python\n- Experience with AWS\n- Nice to have: React experience"
    }))
    assert result["status"] == "extracted"
    assert result["count"] >= 3
    assert any(r["category"] == "nice_to_have" for r in result["requirements"])


def test_execute_tool_extract_resume_sections():
    result = json.loads(execute_tool("extract_resume_sections", {
        "resume_text": "John Doe\nSoftware Engineer\n5 years Python\nAWS certified"
    }))
    assert result["word_count"] > 0
    assert "raw_text" in result


def test_execute_tool_score_requirement():
    result = json.loads(execute_tool("score_requirement", {
        "requirement": "3+ years Python",
        "category": "must_have",
        "resume_text": "I have 5 years of Python experience at Google"
    }))
    assert result["requirement"] == "3+ years Python"
    assert "resume_snippet" in result


def test_execute_tool_critique_analysis():
    scored = [
        {"requirement": "Python", "category": "must_have", "status": "met", "confidence": 0.9, "evidence": "5 years", "suggestion": None},
        {"requirement": "React", "category": "must_have", "status": "missing", "confidence": 0.9, "evidence": None, "suggestion": "Add React"},
        {"requirement": "AWS", "category": "must_have", "status": "missing", "confidence": 0.9, "evidence": None, "suggestion": "Add AWS"},
    ]
    result = json.loads(execute_tool("critique_analysis", {
        "scored_requirements": scored,
        "proposed_score": 75,
        "resume_text": "Python developer"
    }))
    assert result["stats"]["must_have"]["missing"] == 2
    assert result["calculated_score"] <= 52
    assert any("MUST use" in c or "MANDATORY" in c for c in result["checks"])


def test_execute_tool_search_web():
    result = json.loads(execute_tool("search_web", {"query": "test query"}))
    assert "results" in result or "error" in result


def test_execute_tool_finalize():
    data = {"overall_score": 50, "summary": "test"}
    result = json.loads(execute_tool("finalize_analysis", data))
    assert result["status"] == "finalized"
    assert result["data"]["overall_score"] == 50


def test_execute_tool_calculate_experience():
    resume = """John Doe
Software Engineer at Google
Jan 2020 - Dec 2023
- Built Python microservices
- Deployed to AWS

Data Analyst at Startup
Jun 2018 - Dec 2019
- Used Python for data analysis
- SQL queries
"""
    result = json.loads(execute_tool("calculate_experience", {
        "resume_text": resume,
        "skill": "Python"
    }))
    assert result["skill"] == "Python"
    assert result["total_years_with_skill"] >= 4.0
    assert len(result["roles_with_skill"]) >= 1


def test_calculate_experience_no_match():
    resume = """John Doe
Software Engineer at Google
Jan 2020 - Dec 2023
- Built Java microservices
"""
    result = json.loads(execute_tool("calculate_experience", {
        "resume_text": resume,
        "skill": "React"
    }))
    assert result["total_years_with_skill"] == 0


def test_execute_tool_check_ats_keywords():
    resume = "Experienced Python developer with AWS, Docker, and PostgreSQL skills"
    jd = "Requirements: Python, AWS, React, GraphQL, Docker, PostgreSQL, Kubernetes"
    result = json.loads(execute_tool("check_ats_keywords", {
        "resume_text": resume,
        "job_description": jd
    }))
    assert result["total_keywords"] > 0
    assert result["found_in_resume"] > 0
    assert "python" in result["found_keywords"]
    assert result["match_rate_percent"] > 0


def test_execute_tool_infer_related_skills():
    resume = "Experience with Kubernetes, Helm, container orchestration, and Linux administration"
    result = json.loads(execute_tool("infer_related_skills", {
        "missing_skill": "Docker",
        "resume_text": resume
    }))
    assert result["missing_skill"] == "Docker"
    assert result["recommendation"] == "partial"
    assert len(result["related_skills_found_in_resume"]) > 0


def test_infer_related_skills_no_match():
    resume = "Experience with accounting and financial reporting"
    result = json.loads(execute_tool("infer_related_skills", {
        "missing_skill": "Kubernetes",
        "resume_text": resume
    }))
    assert result["recommendation"] == "missing"


def test_execute_tool_unknown():
    result = json.loads(execute_tool("nonexistent_tool", {}))
    assert "error" in result


def _make_mock_response(stop_reason, content):
    resp = MagicMock()
    resp.stop_reason = stop_reason
    resp.content = content
    return resp


def _make_tool_use_block(tool_id, name, input_data):
    block = MagicMock()
    block.type = "tool_use"
    block.id = tool_id
    block.name = name
    block.input = input_data
    return block


@patch("app.analyzer.anthropic.Anthropic")
def test_run_analysis_agent_loop(mock_anthropic_cls):
    mock_client = MagicMock()
    mock_anthropic_cls.return_value = mock_client

    finalize_input = {
        "overall_score": 65,
        "summary": "Moderate match with gaps in frontend",
        "requirements": [
            {"requirement": "Python", "category": "must_have", "status": "met", "confidence": 0.9, "evidence": "5 years Python", "suggestion": None},
        ],
        "skill_gaps": ["React"],
        "strengths": ["Python"],
        "resume_suggestions": ["Add metrics"],
        "rewrite_suggestions": [
            {"original_line": "Built pipeline", "suggested_rewrite": "Built pipeline processing 100K records", "reason": "Add scale"}
        ],
    }

    finalize_block = _make_tool_use_block("tool_1", "finalize_analysis", finalize_input)
    response = _make_mock_response("tool_use", [finalize_block])
    mock_client.messages.create.return_value = response

    result = run_analysis("Resume text here", "Job description here")

    assert result.overall_score == 65
    assert result.summary == "Moderate match with gaps in frontend"
    assert len(result.requirements) == 1
    assert result.skill_gaps == ["React"]
    assert mock_client.messages.create.call_count == 1
