"""
Scoring accuracy validation suite.

Tests the LOCAL scoring tools (ATS, experience calculator, related skills, critique)
against known inputs with expected outputs. These don't call any external API.
"""
import json
import pytest
from app.tools import (
    _calculate_experience,
    _check_ats_keywords,
    _infer_related_skills,
    _critique_analysis,
)


# ============================================================
# 1. EXPERIENCE CALCULATOR ACCURACY
# ============================================================

RESUME_FULL = """
John Doe
Senior Software Engineer

Google — Senior Software Engineer
Jan 2021 - Present
- Built Python microservices handling 10M requests/day
- Designed AWS infrastructure using Lambda, SQS, S3
- Led migration from monolith to Kubernetes

Amazon — Software Engineer
Jun 2018 - Dec 2020
- Developed Python data pipelines with Spark
- Managed PostgreSQL databases
- Built CI/CD pipelines with Jenkins

Startup Inc — Junior Developer
Jan 2016 - May 2018
- Full-stack development with React and Node.js
- Some Python scripting for automation
- MySQL database management

Education:
BS Computer Science, MIT, 2015

Skills: Python, Java, AWS, Docker, Kubernetes, React, SQL, Git
"""


class TestExperienceCalculator:
    def test_python_experience_spans_multiple_roles(self):
        result = json.loads(_calculate_experience(RESUME_FULL, "Python"))
        # Google (2021-present ~5yr) + Amazon (2018-2020 ~2.5yr) + Startup (Python scripting)
        assert result["total_years_with_skill"] >= 6.0
        assert len(result["roles_with_skill"]) >= 2

    def test_react_only_at_startup(self):
        result = json.loads(_calculate_experience(RESUME_FULL, "React"))
        # Startup Inc (2016-2018) has React, but Node.js is a variant match
        # so Google role (which has no React) might not match, but Startup should
        assert result["total_years_with_skill"] >= 2.0

    def test_aws_experience(self):
        result = json.loads(_calculate_experience(RESUME_FULL, "AWS"))
        # Only at Google (2021-present)
        assert result["total_years_with_skill"] >= 3.0
        assert len(result["roles_with_skill"]) >= 1

    def test_nonexistent_skill_returns_zero(self):
        result = json.loads(_calculate_experience(RESUME_FULL, "Rust"))
        assert result["total_years_with_skill"] == 0
        assert len(result["roles_with_skill"]) == 0

    def test_present_means_current_date(self):
        result = json.loads(_calculate_experience(RESUME_FULL, "Python"))
        # "Jan 2021 - Present" should calculate to current date
        google_role = [r for r in result["roles_with_skill"] if "2021" in r.get("start", "")]
        assert len(google_role) >= 1
        assert google_role[0]["years"] >= 4.0

    def test_short_resume(self):
        short = "Jane Smith\nDev at Corp\nMar 2023 - Dec 2023\n- Used Go for backend services"
        result = json.loads(_calculate_experience(short, "Go"))
        assert result["total_years_with_skill"] >= 0.7
        assert result["total_years_with_skill"] <= 1.0

    def test_no_dates_returns_zero(self):
        no_dates = "John Doe\nSkills: Python, Java, AWS\nExperience with distributed systems"
        result = json.loads(_calculate_experience(no_dates, "Python"))
        assert result["total_years_with_skill"] == 0


# ============================================================
# 2. ATS KEYWORD MATCHING ACCURACY
# ============================================================

class TestATSKeywords:
    def test_perfect_match(self):
        resume = "Python developer with AWS, Docker, Kubernetes, React, PostgreSQL experience"
        jd = "Requirements: Python, AWS, Docker, Kubernetes, React, PostgreSQL"
        result = json.loads(_check_ats_keywords(resume, jd))
        assert result["match_rate_percent"] >= 80

    def test_no_match(self):
        resume = "Experienced accountant with Excel and QuickBooks"
        jd = "Requirements: Python, AWS, Docker, Kubernetes, React, GraphQL"
        result = json.loads(_check_ats_keywords(resume, jd))
        assert result["match_rate_percent"] <= 20

    def test_partial_match(self):
        resume = "Python developer with Docker experience and SQL skills"
        jd = "Requirements: Python, AWS, Docker, Kubernetes, React, SQL, GraphQL"
        result = json.loads(_check_ats_keywords(resume, jd))
        assert 30 <= result["match_rate_percent"] <= 70

    def test_missing_keywords_are_correct(self):
        resume = "Python developer"
        jd = "Requirements: Python, React, AWS"
        result = json.loads(_check_ats_keywords(resume, jd))
        assert "python" in result["found_keywords"]
        # React and AWS should be missing
        missing = result["missing_keywords"]
        assert any("react" in m.lower() for m in missing) or any("aws" in m.lower() for m in missing)

    def test_case_insensitive(self):
        resume = "PYTHON developer with DOCKER experience"
        jd = "Requirements: python, docker"
        result = json.loads(_check_ats_keywords(resume, jd))
        assert result["found_in_resume"] >= 2


# ============================================================
# 3. RELATED SKILLS INFERENCE ACCURACY
# ============================================================

class TestRelatedSkills:
    def test_kubernetes_implies_docker(self):
        resume = "Experience with Kubernetes, Helm charts, container orchestration"
        result = json.loads(_infer_related_skills("Docker", resume))
        assert result["recommendation"] == "partial"
        assert len(result["related_skills_found_in_resume"]) > 0

    def test_react_implies_javascript(self):
        resume = "Built frontend with React, Redux, and CSS modules"
        result = json.loads(_infer_related_skills("JavaScript", resume))
        assert result["recommendation"] == "partial"

    def test_python_implies_django(self):
        resume = "Extensive Python experience with Flask and FastAPI"
        result = json.loads(_infer_related_skills("Django", resume))
        assert result["recommendation"] == "partial"
        assert "python" in result["related_skills_found_in_resume"]

    def test_no_relation(self):
        resume = "Experienced in accounting and financial reporting with Excel"
        result = json.loads(_infer_related_skills("Kubernetes", resume))
        assert result["recommendation"] == "missing"
        assert len(result["related_skills_found_in_resume"]) == 0

    def test_aws_related_to_cloud(self):
        resume = "Managed cloud infrastructure on AWS with EC2, S3, Lambda"
        result = json.loads(_infer_related_skills("GCP", resume))
        assert result["recommendation"] == "partial"
        assert "cloud" in result["related_skills_found_in_resume"]

    def test_sql_implies_postgresql(self):
        resume = "Worked with SQL databases, wrote complex queries, MySQL administration"
        result = json.loads(_infer_related_skills("PostgreSQL", resume))
        assert result["recommendation"] == "partial"

    def test_never_returns_met(self):
        """Related skills should NEVER upgrade to 'met', only 'partial'."""
        resume = "Expert in Docker, containers, Linux, Kubernetes, Helm, orchestration, devops"
        result = json.loads(_infer_related_skills("Terraform", resume))
        assert result["recommendation"] in ("partial", "missing")
        assert result["recommendation"] != "met"


# ============================================================
# 4. CRITIQUE / SCORE CALCULATION ACCURACY
# ============================================================

class TestScoreCalculation:
    def _make_scored(self, reqs):
        """Helper: reqs is list of (requirement, category, status, evidence)"""
        return [
            {
                "requirement": r[0],
                "category": r[1],
                "status": r[2],
                "confidence": 0.9,
                "evidence": r[3] if len(r) > 3 else ("some evidence" if r[2] != "missing" else None),
                "suggestion": None,
            }
            for r in reqs
        ]

    def test_all_met_high_score(self):
        scored = self._make_scored([
            ("Python 5+ years", "must_have", "met", "7 years Python"),
            ("AWS experience", "must_have", "met", "3 years AWS"),
            ("Docker", "nice_to_have", "met", "Docker in production"),
        ])
        result = json.loads(_critique_analysis({
            "scored_requirements": scored, "proposed_score": 90, "resume_text": "x"
        }))
        assert result["calculated_score"] >= 85

    def test_one_must_have_missing_caps_at_70(self):
        scored = self._make_scored([
            ("Python", "must_have", "met", "5 years"),
            ("AWS", "must_have", "missing"),
            ("Docker", "nice_to_have", "met", "yes"),
        ])
        result = json.loads(_critique_analysis({
            "scored_requirements": scored, "proposed_score": 75, "resume_text": "x"
        }))
        assert result["calculated_score"] <= 70

    def test_two_must_haves_missing_caps_at_52(self):
        scored = self._make_scored([
            ("Python", "must_have", "met", "5 years"),
            ("AWS", "must_have", "missing"),
            ("Kubernetes", "must_have", "missing"),
            ("Docker", "nice_to_have", "met", "yes"),
        ])
        result = json.loads(_critique_analysis({
            "scored_requirements": scored, "proposed_score": 60, "resume_text": "x"
        }))
        assert result["calculated_score"] <= 52

    def test_three_must_haves_missing_caps_at_38(self):
        scored = self._make_scored([
            ("Python", "must_have", "met", "5 years"),
            ("AWS", "must_have", "missing"),
            ("Kubernetes", "must_have", "missing"),
            ("React", "must_have", "missing"),
        ])
        result = json.loads(_critique_analysis({
            "scored_requirements": scored, "proposed_score": 50, "resume_text": "x"
        }))
        assert result["calculated_score"] <= 38

    def test_all_missing_near_zero(self):
        scored = self._make_scored([
            ("Python", "must_have", "missing"),
            ("AWS", "must_have", "missing"),
            ("React", "must_have", "missing"),
            ("Docker", "nice_to_have", "missing"),
        ])
        result = json.loads(_critique_analysis({
            "scored_requirements": scored, "proposed_score": 10, "resume_text": "x"
        }))
        assert result["calculated_score"] <= 10

    def test_partial_gives_35_percent_credit(self):
        scored = self._make_scored([
            ("Python 5+ years", "must_have", "partial", "3 years only"),
            ("AWS", "must_have", "partial", "some cloud"),
        ])
        result = json.loads(_critique_analysis({
            "scored_requirements": scored, "proposed_score": 30, "resume_text": "x"
        }))
        # 2 partials: (0.35 + 0.35) / 2 * 75 = 26.25, no nice-to-haves = 0
        # But also 0 missing must-haves (they're partial), and partial-heavy penalty (2/2 > 50%)
        assert result["calculated_score"] <= 55

    def test_met_without_evidence_flagged(self):
        scored = self._make_scored([
            ("Python", "must_have", "met"),  # no explicit evidence in tuple
        ])
        # Override to remove evidence
        scored[0]["evidence"] = None
        result = json.loads(_critique_analysis({
            "scored_requirements": scored, "proposed_score": 80, "resume_text": "x"
        }))
        assert any("MANDATORY" in c and "no evidence" in c.lower() for c in result["checks"])

    def test_proposed_score_too_high_flagged(self):
        scored = self._make_scored([
            ("Python", "must_have", "met", "5 years"),
            ("AWS", "must_have", "missing"),
            ("React", "must_have", "missing"),
        ])
        result = json.loads(_critique_analysis({
            "scored_requirements": scored, "proposed_score": 80, "resume_text": "x"
        }))
        assert any("MUST use" in c or "MANDATORY" in c for c in result["checks"])
        assert result["calculated_score"] < 80

    def test_nice_to_have_worth_25_percent(self):
        scored = self._make_scored([
            ("Python", "must_have", "met", "5 years"),
            ("GraphQL", "nice_to_have", "missing"),
            ("Terraform", "nice_to_have", "missing"),
        ])
        result = json.loads(_critique_analysis({
            "scored_requirements": scored, "proposed_score": 70, "resume_text": "x"
        }))
        # 1/1 must-haves met = 75 points, 0/2 nice-to-haves = 0 points
        # But 0 must-have missing, so no missing penalty
        assert result["calculated_score"] >= 70
        assert result["calculated_score"] <= 80


# ============================================================
# 5. END-TO-END SCENARIO TESTS (local tools only)
# ============================================================

class TestEndToEndScenarios:
    """Test realistic scenarios using all local tools together."""

    def test_strong_backend_candidate_for_backend_role(self):
        resume = """
        Senior Python Engineer, 8 years experience
        Google — Staff Engineer, Jan 2020 - Present
        - Designed Python microservices on AWS (Lambda, SQS, DynamoDB)
        - Led team of 5, managed Kubernetes clusters
        - Built CI/CD with GitHub Actions

        Amazon — SDE II, Jun 2016 - Dec 2019
        - Python backend services, PostgreSQL, Redis
        - Docker containerization, 99.99% uptime

        Skills: Python, AWS, Docker, Kubernetes, PostgreSQL, Redis, Git
        """
        jd = "Senior Python Engineer: 5+ years Python, AWS, Docker, Kubernetes, PostgreSQL, CI/CD"

        ats = json.loads(_check_ats_keywords(resume, jd))
        exp = json.loads(_calculate_experience(resume, "Python"))

        assert ats["match_rate_percent"] >= 60
        assert exp["total_years_with_skill"] >= 6.0

    def test_frontend_candidate_for_backend_role(self):
        resume = """
        Frontend Developer, 4 years experience
        Startup — Frontend Engineer, Jan 2020 - Present
        - Built React applications with TypeScript
        - CSS, HTML, responsive design
        - Some Node.js API work

        Skills: React, TypeScript, JavaScript, HTML, CSS, Node.js
        """
        jd = "Backend Engineer: 5+ years Python, AWS, Docker, PostgreSQL, distributed systems, microservices"

        ats = json.loads(_check_ats_keywords(resume, jd))
        exp = json.loads(_calculate_experience(resume, "Python"))
        docker_related = json.loads(_infer_related_skills("Docker", resume))

        assert ats["match_rate_percent"] <= 30
        assert exp["total_years_with_skill"] == 0
        assert docker_related["recommendation"] == "missing"

    def test_partial_match_data_engineer(self):
        resume = """
        Data Analyst, 3 years experience
        Corp — Data Analyst, Jan 2022 - Present
        - SQL queries and reporting with Python pandas
        - Built Tableau dashboards
        - Some Spark experience on Databricks

        Skills: Python, SQL, Tableau, pandas, Spark
        """
        jd = "Senior Data Engineer: 5+ years Python, Spark, Airflow, AWS, Kafka, dbt, Snowflake"

        ats = json.loads(_check_ats_keywords(resume, jd))
        exp_python = json.loads(_calculate_experience(resume, "Python"))
        airflow_related = json.loads(_infer_related_skills("Airflow", resume))
        kafka_related = json.loads(_infer_related_skills("Kafka", resume))

        assert ats["match_rate_percent"] >= 20
        assert ats["match_rate_percent"] <= 60
        assert exp_python["total_years_with_skill"] >= 2.0
        assert exp_python["total_years_with_skill"] <= 5.0
        assert airflow_related["recommendation"] == "partial"  # has Python, data pipelines related
        assert kafka_related["recommendation"] in ("partial", "missing")
