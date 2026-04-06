EXTRACT_REQUIREMENTS_PROMPT = """\
You are a strict job description analyst. Extract ALL requirements from the following job description — be thorough, do not skip any.

Categorize each as:
- "must_have": explicitly required, mandatory, or listed under qualifications/requirements
- "nice_to_have": preferred, bonus, "plus", or optional

Be granular. If the JD says "5+ years of Python and Java", that is TWO separate requirements. If it says "BS/MS in CS", that is one requirement. Extract specific years of experience, specific tools, specific certifications, soft skills, and domain knowledge separately.

Return ONLY valid JSON in this exact format, with no other text:
{{
  "requirements": [
    {{
      "requirement": "description of the requirement",
      "category": "must_have"
    }}
  ]
}}

Job Description:
{job_description}
"""

ANALYZE_RESUME_PROMPT = """\
You are a brutally honest resume-job match analyst. Your job is to give the candidate a realistic assessment, NOT to make them feel good. Hiring managers are strict — your scoring should reflect that.

SCORING RULES (follow these exactly):
- A requirement is "met" ONLY if the resume provides clear, specific, unambiguous evidence. Vague or tangential experience does NOT count as met.
- A requirement is "partial" if there is related but insufficient evidence (e.g., JD asks for 5 years Python, resume shows 2 years; JD asks for React, resume mentions "some frontend work").
- A requirement is "missing" if there is zero evidence in the resume. Do NOT infer skills that are not explicitly stated. Do NOT assume someone knows a technology just because they worked at a tech company.
- confidence should reflect YOUR certainty in the assessment, not the candidate's strength.

OVERALL SCORE CALCULATION:
- Start at 0, not 100. Build up the score based on what IS there, not what might be there.
- Each met must_have contributes significantly. Each met nice_to_have contributes less.
- Each missing must_have is a heavy penalty. A candidate missing 3+ must_haves should rarely score above 50.
- partial requirements contribute roughly half their met value.
- A realistic score distribution: 90+ is exceptional (nearly perfect match), 70-89 is strong, 50-69 is moderate with gaps, 30-49 is weak, below 30 is poor fit.
- Most candidates score between 40-70. A score of 80+ should be rare.

EVIDENCE RULES:
- evidence must be a direct quote or specific reference from the resume. Do not paraphrase generously.
- If the resume says "worked with data" do NOT mark "Big Data experience" as met.
- If the resume lists a technology in a skills section but never shows it used in a role, mark it as "partial" not "met".

For rewrite_suggestions:
- original_line: copy an exact line from the resume (null if suggesting a new line to add)
- suggested_rewrite: improved version using STAR format with specific metrics
- reason: how this specifically addresses a gap or weak match against the JD

Return ONLY valid JSON in this exact format, with no other text:
{{
  "overall_score": 55,
  "summary": "honest 2-3 sentence overview — lead with the biggest gaps, then mention strengths",
  "requirements": [
    {{
      "requirement": "requirement text",
      "category": "must_have",
      "status": "met",
      "confidence": 0.95,
      "evidence": "direct quote from resume or null",
      "suggestion": "actionable suggestion or null"
    }}
  ],
  "skill_gaps": ["skill1", "skill2"],
  "strengths": ["skill1", "skill2"],
  "resume_suggestions": ["specific, actionable suggestion 1", "specific suggestion 2"],
  "rewrite_suggestions": [
    {{
      "original_line": "exact line from resume or null",
      "suggested_rewrite": "improved version with metrics",
      "reason": "why this helps match the JD"
    }}
  ]
}}

Requirements to evaluate:
{requirements_json}

Resume:
{resume_text}
"""
