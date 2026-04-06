import json
import re
from typing import Generator

import anthropic

from app.config import settings
from app.models import AnalysisResult
from app.tools import (
    AGENT_TOOLS, execute_tool,
    _extract_requirements, _extract_resume_sections,
    _check_ats_keywords, _calculate_experience,
    _infer_related_skills, _search_web,
)

MAX_TURNS = 15

TOOL_LABELS = {
    "score_requirement": "Scoring requirement",
    "search_web": "Researching",
    "critique_analysis": "Self-critiquing scores",
    "generate_rewrites": "Generating rewrite suggestions",
    "finalize_analysis": "Finalizing analysis",
    "infer_related_skills": "Checking related skills",
}

# Tools the agent can still call — remove the ones we pre-compute
AGENT_TOOL_NAMES_KEPT = {
    "score_requirement", "search_web", "critique_analysis",
    "generate_rewrites", "finalize_analysis", "infer_related_skills",
}
AGENT_TOOLS_SLIM = [t for t in AGENT_TOOLS if t["name"] in AGENT_TOOL_NAMES_KEPT]

SYSTEM_PROMPT = """\
You are an expert resume-job match analyst agent. Data tools have ALREADY been run for you — their results are in the initial message. Use that data to score accurately.

PRE-COMPUTED DATA (already provided):
- Requirements extracted from JD (with must_have/nice_to_have categories)
- Resume sections parsed
- ATS keyword scan results (exact keyword match rate + missing keywords)
- Years of experience calculated for relevant skills
- Related skills inferred for potential gaps

YOUR WORKFLOW — be fast, minimize turns:

STEP 1: Call score_requirement for ALL requirements in a SINGLE turn. Use the pre-computed data:
  - ATS scan told you which keywords are present/missing
  - Experience calculator told you actual years
  - Use evidence from resume text

STEP 2: For any "missing" requirement, optionally call infer_related_skills. Multiple per turn.

STEP 3: Call critique_analysis — MANDATORY. It returns calculated_score. You MUST use it (within +/-5).

STEP 4: Call generate_rewrites AND finalize_analysis in the SAME turn.

SPEED: Call ALL score_requirement tools in ONE turn. Do NOT score one at a time.

SCORING RULES:
- "met" = clear, specific, unambiguous evidence in resume. Every "met" MUST have a direct quote.
- "partial" = some evidence but not sufficient, OR related skills found
- "missing" = no evidence AND no related skills
- For years requirements: use the pre-computed experience data. If JD says "5+ years" and data shows 3 years → "partial". Shows 0 → "missing".
- Skills listed without demonstrated use in a role = "partial" at best
- The critique tool's calculated_score is FINAL. Do NOT override it.

ATS RULES:
- If ATS match rate < 40%, mention it prominently in summary
- Missing ATS keywords should drive rewrite suggestions

Be brutally honest. The candidate needs truth, not flattery."""


def _precompute_data(resume_text: str, job_description: str) -> dict:
    """Run all local tools upfront to eliminate API round trips."""
    requirements_data = json.loads(_extract_requirements(job_description))
    resume_data = json.loads(_extract_resume_sections(resume_text))
    ats_data = json.loads(_check_ats_keywords(resume_text, job_description))

    # Calculate experience for any requirement mentioning years
    experience_results = {}
    for req in requirements_data.get("requirements", []):
        req_text = req["requirement"].lower()
        years_match = re.search(r'(\d+)\+?\s*years?\s+(?:of\s+)?(.+?)(?:\.|,|$)', req_text)
        if years_match:
            skill = years_match.group(2).strip()
            if skill and skill not in experience_results:
                exp_data = json.loads(_calculate_experience(resume_text, skill))
                experience_results[skill] = exp_data

    # Pre-check related skills for missing ATS keywords
    related_skills_data = {}
    for kw in ats_data.get("missing_keywords", [])[:10]:
        rs_data = json.loads(_infer_related_skills(kw, resume_text))
        if rs_data["recommendation"] == "partial":
            related_skills_data[kw] = rs_data

    # Try web search for company context
    web_results = None
    jd_lower = job_description.lower()
    company_patterns = re.findall(r'(?:at|about|join)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)', job_description)
    if company_patterns:
        query = f"{company_patterns[0]} engineering tech stack"
        web_results = json.loads(_search_web(query))

    return {
        "requirements": requirements_data,
        "resume": resume_data,
        "ats": ats_data,
        "experience": experience_results,
        "related_skills": related_skills_data,
        "web_research": web_results,
    }


def _format_precomputed(data: dict) -> str:
    """Format pre-computed data into a readable block for the agent."""
    parts = []

    parts.append("=== PRE-COMPUTED DATA (use this for scoring) ===\n")

    # Requirements
    reqs = data["requirements"]
    parts.append(f"REQUIREMENTS ({reqs['count']} found):")
    for r in reqs.get("requirements", []):
        parts.append(f"  [{r['category']}] {r['requirement']}")
    parts.append("")

    # ATS
    ats = data["ats"]
    parts.append(f"ATS KEYWORD SCAN: {ats['match_rate_percent']}% match ({ats['found_in_resume']}/{ats['total_keywords']} keywords)")
    parts.append(f"  Found: {', '.join(ats['found_keywords'][:20])}")
    parts.append(f"  Missing: {', '.join(ats['missing_keywords'][:20])}")
    parts.append("")

    # Experience
    if data["experience"]:
        parts.append("EXPERIENCE CALCULATIONS:")
        for skill, exp in data["experience"].items():
            parts.append(f"  {skill}: {exp['total_years_with_skill']} years across {len(exp['roles_with_skill'])} role(s)")
        parts.append("")

    # Related skills
    if data["related_skills"]:
        parts.append("RELATED SKILLS (missing keywords with related skills found):")
        for kw, rs in data["related_skills"].items():
            parts.append(f"  {kw}: found related [{', '.join(rs['related_skills_found_in_resume'][:5])}] → recommend '{rs['recommendation']}'")
        parts.append("")

    # Web research
    if data["web_research"] and data["web_research"].get("results"):
        parts.append("COMPANY RESEARCH:")
        for snippet in data["web_research"]["results"][:3]:
            parts.append(f"  - {snippet[:200]}")
        parts.append("")

    # Resume
    parts.append(f"RESUME ({data['resume']['word_count']} words, {data['resume']['line_count']} lines)")
    parts.append("")

    return "\n".join(parts)


def run_analysis_streaming(resume_text: str, job_description: str) -> Generator[dict, None, None]:
    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

    yield {"type": "progress", "step": "Running ATS keyword scan"}
    yield {"type": "progress", "step": "Calculating years of experience"}
    yield {"type": "progress", "step": "Checking related skills"}
    yield {"type": "progress", "step": "Researching company"}

    precomputed = _precompute_data(resume_text, job_description)
    precomputed_text = _format_precomputed(precomputed)

    yield {"type": "progress", "step": f"Pre-analysis complete: {precomputed['ats']['match_rate_percent']}% ATS match"}

    messages = [
        {
            "role": "user",
            "content": (
                f"{precomputed_text}\n"
                f"JOB DESCRIPTION:\n{job_description}\n\n"
                f"RESUME:\n{resume_text}\n\n"
                f"Now score ALL requirements and produce the final analysis. "
                f"Call score_requirement for EVERY requirement in a SINGLE turn, "
                f"then critique_analysis, then generate_rewrites + finalize_analysis."
            )
        }
    ]

    for turn in range(MAX_TURNS):
        yield {"type": "progress", "step": f"Agent thinking (turn {turn + 1})"}

        response = client.messages.create(
            model=settings.LLM_MODEL,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=AGENT_TOOLS_SLIM,
            messages=messages,
        )

        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text") and block.text:
                    try:
                        result = _parse_text_response(block.text)
                        yield {"type": "result", "data": result.model_dump()}
                        return
                    except (json.JSONDecodeError, ValueError):
                        pass
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": "You must call the finalize_analysis tool to produce the final result. Do not respond with plain text."})
            continue

        tool_results = []
        has_finalize = False
        finalize_data = None

        for block in response.content:
            if block.type == "tool_use":
                label = TOOL_LABELS.get(block.name, block.name)
                if block.name == "score_requirement":
                    req_name = block.input.get("requirement", "")
                    label = f"Scoring: {req_name[:60]}"
                elif block.name == "search_web":
                    query = block.input.get("query", "")
                    label = f"Searching: {query[:60]}"
                elif block.name == "infer_related_skills":
                    skill = block.input.get("missing_skill", "")
                    label = f"Checking related skills: {skill}"

                yield {"type": "progress", "step": label}

                result = execute_tool(block.name, block.input)

                if block.name == "finalize_analysis":
                    has_finalize = True
                    finalize_data = block.input

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

        if has_finalize and finalize_data:
            analysis = AnalysisResult(**finalize_data)
            yield {"type": "result", "data": analysis.model_dump()}
            return

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

    raise ValueError("Agent exceeded maximum turns without producing a result")


def run_analysis(resume_text: str, job_description: str) -> AnalysisResult:
    result = None
    for event in run_analysis_streaming(resume_text, job_description):
        if event["type"] == "result":
            result = AnalysisResult(**event["data"])
    if result is None:
        raise ValueError("Analysis produced no result")
    return result


def _parse_text_response(text: str) -> AnalysisResult:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    data = json.loads(text)
    return AnalysisResult(**data)
