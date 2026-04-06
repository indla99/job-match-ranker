import json
import re
from datetime import datetime
from urllib.parse import quote_plus
from urllib.request import urlopen, Request

# ---------------------------------------------------------------------------
# Skill knowledge graph — maps a skill to related/adjacent skills
# If someone knows skill X, they likely have exposure to these related skills
# ---------------------------------------------------------------------------
SKILL_GRAPH = {
    "python": ["pip", "virtualenv", "pytest", "flask", "django", "fastapi", "pandas", "numpy"],
    "java": ["maven", "gradle", "spring", "junit", "jvm"],
    "javascript": ["html", "css", "dom", "npm", "node.js"],
    "typescript": ["javascript", "html", "css", "npm", "node.js"],
    "react": ["javascript", "jsx", "redux", "html", "css", "frontend"],
    "angular": ["typescript", "javascript", "html", "css", "frontend", "rxjs"],
    "vue": ["javascript", "html", "css", "frontend"],
    "node.js": ["javascript", "npm", "express"],
    "django": ["python", "orm", "sql", "rest api"],
    "flask": ["python", "rest api"],
    "fastapi": ["python", "rest api", "pydantic", "async"],
    "spring": ["java", "maven", "rest api", "microservices"],
    "docker": ["containers", "linux", "devops", "ci/cd"],
    "kubernetes": ["docker", "containers", "orchestration", "devops", "helm", "yaml"],
    "aws": ["cloud", "ec2", "s3", "lambda", "iam", "cloudformation"],
    "azure": ["cloud", "devops", "active directory"],
    "gcp": ["cloud", "bigquery", "cloud functions"],
    "terraform": ["infrastructure as code", "devops", "cloud", "hcl"],
    "jenkins": ["ci/cd", "devops", "automation"],
    "github actions": ["ci/cd", "devops", "automation", "git"],
    "git": ["version control", "github", "gitlab"],
    "sql": ["databases", "relational databases", "queries"],
    "postgresql": ["sql", "databases", "relational databases"],
    "mysql": ["sql", "databases", "relational databases"],
    "mongodb": ["nosql", "databases", "document stores"],
    "redis": ["caching", "nosql", "in-memory"],
    "elasticsearch": ["search", "nosql", "logging", "elk"],
    "kafka": ["streaming", "message queues", "event-driven", "distributed systems"],
    "rabbitmq": ["message queues", "event-driven"],
    "graphql": ["api", "query language"],
    "rest api": ["http", "api design", "json"],
    "microservices": ["distributed systems", "api", "docker", "service mesh"],
    "machine learning": ["python", "data science", "statistics", "modeling"],
    "deep learning": ["machine learning", "neural networks", "tensorflow", "pytorch"],
    "tensorflow": ["deep learning", "machine learning", "python"],
    "pytorch": ["deep learning", "machine learning", "python"],
    "pandas": ["python", "data analysis", "data manipulation"],
    "spark": ["big data", "distributed computing", "python", "scala"],
    "hadoop": ["big data", "distributed computing", "hdfs", "mapreduce"],
    "linux": ["bash", "shell scripting", "unix", "command line"],
    "bash": ["linux", "shell scripting", "command line"],
    "ci/cd": ["automation", "devops", "testing", "deployment"],
    "agile": ["scrum", "kanban", "sprint planning", "jira"],
    "scrum": ["agile", "sprint planning", "daily standups"],
    "go": ["golang", "concurrency", "microservices"],
    "rust": ["systems programming", "memory safety", "concurrency"],
    "c++": ["c", "systems programming", "oop", "memory management"],
    "scala": ["jvm", "functional programming", "spark"],
    "r": ["statistics", "data analysis", "data visualization"],
    "tableau": ["data visualization", "bi", "dashboards"],
    "power bi": ["data visualization", "bi", "dashboards", "microsoft"],
    "airflow": ["data pipelines", "orchestration", "python", "etl"],
    "dbt": ["data transformation", "sql", "analytics engineering"],
    "snowflake": ["data warehouse", "sql", "cloud", "analytics"],
    "databricks": ["spark", "data engineering", "machine learning", "lakehouse"],
}


AGENT_TOOLS = [
    {
        "name": "extract_requirements",
        "description": "Parse a job description and extract every individual requirement. Returns structured list of requirements with must_have/nice_to_have categories. Call this FIRST before scoring.",
        "input_schema": {
            "type": "object",
            "properties": {
                "job_description": {
                    "type": "string",
                    "description": "The full job description text"
                }
            },
            "required": ["job_description"]
        }
    },
    {
        "name": "extract_resume_sections",
        "description": "Parse a resume into structured sections (experience, skills, education, projects, certifications). Use this to understand what the candidate actually has before scoring.",
        "input_schema": {
            "type": "object",
            "properties": {
                "resume_text": {
                    "type": "string",
                    "description": "The full resume text"
                }
            },
            "required": ["resume_text"]
        }
    },
    {
        "name": "calculate_experience",
        "description": "Calculate actual years of experience from resume dates. Pass the full resume text and the skill/technology to measure. Returns date ranges found, total years calculated, and job titles where the skill was used. ALWAYS call this when a requirement mentions years of experience (e.g. '5+ years Python').",
        "input_schema": {
            "type": "object",
            "properties": {
                "resume_text": {
                    "type": "string",
                    "description": "The full resume text"
                },
                "skill": {
                    "type": "string",
                    "description": "The skill/technology to measure experience for (e.g. 'Python', 'AWS', 'project management')"
                }
            },
            "required": ["resume_text", "skill"]
        }
    },
    {
        "name": "check_ats_keywords",
        "description": "Check if the resume contains exact keywords from the job description. ATS (Applicant Tracking Systems) do literal keyword matching — this tool tells you which JD keywords are present vs missing in the resume. Call this BEFORE scoring to understand keyword coverage.",
        "input_schema": {
            "type": "object",
            "properties": {
                "resume_text": {
                    "type": "string",
                    "description": "The full resume text"
                },
                "job_description": {
                    "type": "string",
                    "description": "The full job description text"
                }
            },
            "required": ["resume_text", "job_description"]
        }
    },
    {
        "name": "infer_related_skills",
        "description": "Check if the candidate has skills related to a missing requirement. If a JD asks for Docker and the resume shows Kubernetes, the candidate likely knows Docker. Returns related skills found and a recommendation (partial/missing). This does NOT mean the requirement is 'met' — only that it might be 'partial' instead of 'missing'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "missing_skill": {
                    "type": "string",
                    "description": "The skill/technology from the JD that appears missing"
                },
                "resume_text": {
                    "type": "string",
                    "description": "The full resume text"
                }
            },
            "required": ["missing_skill", "resume_text"]
        }
    },
    {
        "name": "score_requirement",
        "description": "Score a single requirement against the resume. Call this for EACH requirement individually for thorough analysis. Returns status (met/partial/missing), confidence, evidence, and suggestion.",
        "input_schema": {
            "type": "object",
            "properties": {
                "requirement": {
                    "type": "string",
                    "description": "The requirement to evaluate"
                },
                "category": {
                    "type": "string",
                    "enum": ["must_have", "nice_to_have"],
                    "description": "Whether this is must_have or nice_to_have"
                },
                "resume_text": {
                    "type": "string",
                    "description": "The full resume text to search for evidence"
                }
            },
            "required": ["requirement", "category", "resume_text"]
        }
    },
    {
        "name": "search_web",
        "description": "Search the web for context about the company, role, or technology. MANDATORY: Call this at least once to research the company posting the job. This helps you understand what they actually need vs what they wrote in the JD.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query (e.g. 'Google software engineer tech stack', 'average years experience senior data engineer')"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "critique_analysis",
        "description": "Self-critique your current analysis. Pass in your scored requirements and overall assessment. This tool calculates the EXACT score mathematically and challenges your scoring. MANDATORY before finalizing.",
        "input_schema": {
            "type": "object",
            "properties": {
                "scored_requirements": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "requirement": {"type": "string"},
                            "category": {"type": "string"},
                            "status": {"type": "string"},
                            "confidence": {"type": "number"},
                            "evidence": {"type": ["string", "null"]},
                            "suggestion": {"type": ["string", "null"]}
                        }
                    },
                    "description": "The requirements you have scored so far"
                },
                "proposed_score": {
                    "type": "integer",
                    "description": "The overall score you are considering giving"
                },
                "resume_text": {
                    "type": "string",
                    "description": "The resume text for re-checking"
                }
            },
            "required": ["scored_requirements", "proposed_score", "resume_text"]
        }
    },
    {
        "name": "generate_rewrites",
        "description": "Generate specific resume line rewrite suggestions based on the gaps and partial matches found. Call this AFTER scoring and critiquing.",
        "input_schema": {
            "type": "object",
            "properties": {
                "resume_text": {
                    "type": "string",
                    "description": "The full resume text"
                },
                "gaps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of missing or partially met requirements"
                },
                "job_description": {
                    "type": "string",
                    "description": "The original job description for context"
                }
            },
            "required": ["resume_text", "gaps", "job_description"]
        }
    },
    {
        "name": "finalize_analysis",
        "description": "Produce the final analysis result. Call this LAST after all scoring, critiquing, and rewrite generation is complete.",
        "input_schema": {
            "type": "object",
            "properties": {
                "overall_score": {
                    "type": "integer",
                    "description": "Final match score 0-100"
                },
                "summary": {
                    "type": "string",
                    "description": "2-3 sentence honest summary"
                },
                "requirements": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "requirement": {"type": "string"},
                            "category": {"type": "string"},
                            "status": {"type": "string"},
                            "confidence": {"type": "number"},
                            "evidence": {"type": ["string", "null"]},
                            "suggestion": {"type": ["string", "null"]}
                        }
                    }
                },
                "skill_gaps": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "strengths": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "resume_suggestions": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "rewrite_suggestions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "original_line": {"type": ["string", "null"]},
                            "suggested_rewrite": {"type": "string"},
                            "reason": {"type": "string"}
                        }
                    }
                }
            },
            "required": ["overall_score", "summary", "requirements", "skill_gaps", "strengths", "resume_suggestions", "rewrite_suggestions"]
        }
    }
]


def execute_tool(name: str, input_data: dict) -> str:
    if name == "extract_requirements":
        return _extract_requirements(input_data["job_description"])
    elif name == "extract_resume_sections":
        return _extract_resume_sections(input_data["resume_text"])
    elif name == "calculate_experience":
        return _calculate_experience(input_data["resume_text"], input_data["skill"])
    elif name == "check_ats_keywords":
        return _check_ats_keywords(input_data["resume_text"], input_data["job_description"])
    elif name == "infer_related_skills":
        return _infer_related_skills(input_data["missing_skill"], input_data["resume_text"])
    elif name == "score_requirement":
        return _score_requirement(input_data)
    elif name == "search_web":
        return _search_web(input_data["query"])
    elif name == "critique_analysis":
        return _critique_analysis(input_data)
    elif name == "generate_rewrites":
        return _generate_rewrites(input_data)
    elif name == "finalize_analysis":
        return json.dumps({"status": "finalized", "data": input_data})
    else:
        return json.dumps({"error": f"Unknown tool: {name}"})


def _extract_requirements(jd: str) -> str:
    lines = jd.split("\n")
    requirements = []
    for line in lines:
        line = line.strip().lstrip("-•*>").strip()
        if len(line) > 5:
            cat = "nice_to_have" if any(w in line.lower() for w in ["nice", "prefer", "bonus", "plus", "ideal"]) else "must_have"
            requirements.append({"requirement": line, "category": cat})
    return json.dumps({
        "status": "extracted",
        "count": len(requirements),
        "requirements": requirements,
        "note": "Review these and use your judgment to recategorize if needed. The automated extraction is a starting point."
    })


def _extract_resume_sections(text: str) -> str:
    sections = {
        "raw_text": text[:3000],
        "line_count": len(text.split("\n")),
        "word_count": len(text.split()),
        "note": "Resume text loaded. Analyze each section carefully — look for specific technologies, years of experience, metrics, and concrete achievements."
    }
    return json.dumps(sections)


# ---------------------------------------------------------------------------
# NEW: Calculate years of experience from dates
# ---------------------------------------------------------------------------
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

def _parse_date(s: str) -> datetime | None:
    s = s.strip().lower()
    if s in ("present", "current", "now", "ongoing"):
        return datetime.now()

    # "Jan 2021", "January 2021"
    for month_name, month_num in _MONTH_MAP.items():
        if month_name in s:
            year_match = re.search(r'20\d{2}|19\d{2}', s)
            if year_match:
                return datetime(int(year_match.group()), month_num, 1)

    # "2021" alone
    year_match = re.search(r'^(20\d{2}|19\d{2})$', s)
    if year_match:
        return datetime(int(year_match.group()), 1, 1)

    # "01/2021", "1/2021"
    slash_match = re.search(r'(\d{1,2})[/\-](\d{4})', s)
    if slash_match:
        return datetime(int(slash_match.group(2)), int(slash_match.group(1)), 1)

    return None


def _calculate_experience(resume_text: str, skill: str) -> str:
    skill_lower = skill.lower()
    lines = resume_text.split("\n")

    # Find date ranges in the resume
    date_pattern = re.compile(
        r'((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\.?\s*\d{4}|\d{1,2}[/\-]\d{4}|\d{4})'
        r'\s*[-–—to]+\s*'
        r'((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\.?\s*\d{4}|\d{1,2}[/\-]\d{4}|\d{4}|present|current|now|ongoing)',
        re.IGNORECASE
    )

    roles = []
    total_months = 0
    skill_mentioned_in_roles = []

    for i, line in enumerate(lines):
        matches = date_pattern.findall(line)
        if not matches:
            continue

        for start_str, end_str in matches:
            start_date = _parse_date(start_str)
            end_date = _parse_date(end_str)
            if not start_date or not end_date:
                continue

            months = max(1, (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month))

            # Check if skill is mentioned near this date range (within 10 lines below)
            context = "\n".join(lines[max(0, i-1):min(len(lines), i+10)]).lower()
            skill_found = skill_lower in context

            # Also check for common abbreviations/variants
            skill_variants = [skill_lower]
            if skill_lower == "javascript":
                skill_variants.extend(["js", "node.js", "react", "angular", "vue"])
            elif skill_lower == "python":
                skill_variants.extend(["django", "flask", "fastapi", "pandas", "numpy"])
            elif skill_lower == "java":
                skill_variants.extend(["spring", "maven", "gradle"])
            elif skill_lower in ("amazon web services", "aws"):
                skill_variants.extend(["aws", "amazon web services", "ec2", "s3", "lambda"])
            elif skill_lower in ("google cloud", "gcp"):
                skill_variants.extend(["gcp", "google cloud", "bigquery"])

            if not skill_found:
                skill_found = any(v in context for v in skill_variants)

            role_info = {
                "line": line.strip(),
                "start": start_str,
                "end": end_str,
                "months": months,
                "years": round(months / 12, 1),
                "skill_mentioned": skill_found,
            }
            roles.append(role_info)

            if skill_found:
                total_months += months
                skill_mentioned_in_roles.append(role_info)

    total_years = round(total_months / 12, 1) if total_months > 0 else 0

    return json.dumps({
        "skill": skill,
        "total_years_with_skill": total_years,
        "total_months_with_skill": total_months,
        "roles_with_skill": skill_mentioned_in_roles,
        "all_roles_found": roles,
        "note": (
            f"Found {total_years} years of experience with '{skill}' across {len(skill_mentioned_in_roles)} role(s). "
            f"Total roles found in resume: {len(roles)}. "
            "Use this data to determine if a years-of-experience requirement is met, partial, or missing. "
            "If the skill is mentioned in skills section but not in any role context, it should be 'partial' at best."
        )
    })


# ---------------------------------------------------------------------------
# ATS keyword matching — comprehensive skill dictionary approach
# ---------------------------------------------------------------------------

# Master skill dictionary: canonical name → list of variations ATS might match
# This is how real ATS systems work — they have skill taxonomies
_SKILL_DICTIONARY = {
    # Languages
    "python": ["python", "python3", "py"],
    "java": ["java", "jvm"],
    "javascript": ["javascript", "js", "ecmascript", "es6", "es2015"],
    "typescript": ["typescript", "ts"],
    "go": ["go", "golang"],
    "rust": ["rust"],
    "c++": ["c++", "cpp", "c plus plus"],
    "c#": ["c#", "csharp", "c sharp", ".net"],
    "ruby": ["ruby", "ruby on rails", "rails"],
    "php": ["php", "laravel"],
    "swift": ["swift", "swiftui"],
    "kotlin": ["kotlin"],
    "scala": ["scala"],
    "r": ["\\br\\b"],  # special: needs word boundary
    "sql": ["sql", "structured query language"],
    "bash": ["bash", "shell", "shell scripting"],
    "perl": ["perl"],
    # Frontend
    "react": ["react", "reactjs", "react.js", "react js"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js"],
    "next.js": ["next.js", "nextjs", "next js"],
    "svelte": ["svelte"],
    "html": ["html", "html5"],
    "css": ["css", "css3", "sass", "scss", "less", "tailwind"],
    "redux": ["redux"],
    "webpack": ["webpack"],
    # Backend frameworks
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi", "fast api"],
    "spring": ["spring", "spring boot", "springboot"],
    "express": ["express", "expressjs", "express.js"],
    "node.js": ["node.js", "nodejs", "node js", "node"],
    "asp.net": ["asp.net", "aspnet"],
    "rails": ["rails", "ruby on rails"],
    "laravel": ["laravel"],
    # Databases
    "postgresql": ["postgresql", "postgres", "psql"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "elasticsearch": ["elasticsearch", "elastic search", "elk"],
    "dynamodb": ["dynamodb", "dynamo db"],
    "cassandra": ["cassandra"],
    "sqlite": ["sqlite"],
    "oracle": ["oracle", "oracle db"],
    "sql server": ["sql server", "mssql"],
    # Cloud
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "ec2": ["ec2"],
    "s3": ["s3"],
    "lambda": ["lambda", "aws lambda"],
    "ecs": ["ecs"],
    "eks": ["eks"],
    "rds": ["rds"],
    "sqs": ["sqs"],
    "sns": ["sns"],
    "cloudformation": ["cloudformation", "cloud formation"],
    "cdk": ["cdk", "aws cdk"],
    # DevOps / Infra
    "docker": ["docker", "dockerfile", "container", "containers"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform", "tf"],
    "ansible": ["ansible"],
    "jenkins": ["jenkins"],
    "github actions": ["github actions"],
    "gitlab ci": ["gitlab ci", "gitlab-ci"],
    "circleci": ["circleci", "circle ci"],
    "ci/cd": ["ci/cd", "ci cd", "cicd", "continuous integration", "continuous deployment", "continuous delivery"],
    "helm": ["helm"],
    "prometheus": ["prometheus"],
    "grafana": ["grafana"],
    "datadog": ["datadog"],
    "new relic": ["new relic", "newrelic"],
    "nginx": ["nginx"],
    "linux": ["linux", "unix"],
    "git": ["git"],
    "github": ["github"],
    "gitlab": ["gitlab"],
    # Data
    "spark": ["spark", "pyspark", "apache spark"],
    "hadoop": ["hadoop"],
    "kafka": ["kafka", "apache kafka"],
    "airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt", "data build tool"],
    "snowflake": ["snowflake"],
    "databricks": ["databricks"],
    "bigquery": ["bigquery", "big query"],
    "redshift": ["redshift"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "etl": ["etl"],
    "data pipeline": ["data pipeline", "data pipelines"],
    "data warehouse": ["data warehouse", "data warehousing", "dwh"],
    # ML/AI
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "tensorflow": ["tensorflow", "tf"],
    "pytorch": ["pytorch", "torch"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "cv"],
    "llm": ["llm", "large language model", "large language models"],
    "generative ai": ["generative ai", "genai", "gen ai"],
    # APIs / Architecture
    "rest api": ["rest api", "rest", "restful", "rest apis"],
    "graphql": ["graphql"],
    "grpc": ["grpc"],
    "microservices": ["microservices", "micro services", "micro-services"],
    "distributed systems": ["distributed systems", "distributed system"],
    "event-driven": ["event-driven", "event driven"],
    "message queue": ["message queue", "message queues", "mq"],
    "api design": ["api design"],
    "websocket": ["websocket", "websockets"],
    # Testing
    "unit testing": ["unit testing", "unit tests", "unit test"],
    "pytest": ["pytest"],
    "jest": ["jest"],
    "selenium": ["selenium"],
    "cypress": ["cypress"],
    "tdd": ["tdd", "test-driven development", "test driven development"],
    # Methodology / Process
    "agile": ["agile"],
    "scrum": ["scrum"],
    "kanban": ["kanban"],
    "jira": ["jira"],
    "confluence": ["confluence"],
    # BI / Viz
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "looker": ["looker"],
    "excel": ["excel"],
    # Security
    "oauth": ["oauth", "oauth2", "oauth 2.0"],
    "jwt": ["jwt", "json web token"],
    "ssl": ["ssl", "tls", "ssl/tls"],
    "encryption": ["encryption", "encrypted"],
    # Mobile
    "ios": ["ios"],
    "android": ["android"],
    "react native": ["react native"],
    "flutter": ["flutter"],
    # Other
    "rabbitmq": ["rabbitmq", "rabbit mq"],
    "celery": ["celery"],
    "memcached": ["memcached"],
    "graphdb": ["graph database", "neo4j"],
    "blockchain": ["blockchain"],
    "solidity": ["solidity"],
}


def _check_ats_keywords(resume_text: str, jd_text: str) -> str:
    resume_lower = resume_text.lower()
    jd_lower = jd_text.lower()

    # Step 1: Find which skills from our dictionary appear in the JD
    jd_skills = {}  # canonical_name → True
    for canonical, variants in _SKILL_DICTIONARY.items():
        for variant in variants:
            if variant in jd_lower:
                jd_skills[canonical] = True
                break

    # Step 2: For each JD skill, check if it's in the resume
    found = []
    missing = []
    for canonical in sorted(jd_skills.keys()):
        variants = _SKILL_DICTIONARY[canonical]
        in_resume = any(v in resume_lower for v in variants)
        if in_resume:
            found.append(canonical)
        else:
            missing.append(canonical)

    match_rate = round(len(found) / max(len(jd_skills), 1) * 100)

    return json.dumps({
        "total_keywords": len(jd_skills),
        "found_in_resume": len(found),
        "missing_from_resume": len(missing),
        "match_rate_percent": match_rate,
        "found_keywords": sorted(found),
        "missing_keywords": sorted(missing),
        "ats_note": (
            f"ATS keyword match rate: {match_rate}%. "
            f"Scanned {len(_SKILL_DICTIONARY)} known skills, found {len(jd_skills)} in JD, "
            f"{len(found)} matched in resume. "
            f"Missing: {', '.join(sorted(missing)[:15]) if missing else 'none'}. "
            "Most ATS systems require 60%+ keyword match to pass initial screening."
        )
    })


# ---------------------------------------------------------------------------
# NEW: Related skill inference
# ---------------------------------------------------------------------------
def _infer_related_skills(missing_skill: str, resume_text: str) -> str:
    resume_lower = resume_text.lower()
    missing_lower = missing_skill.lower().strip()

    # Find what the missing skill is related to
    related_in_graph = set()
    # Check if the missing skill maps to related skills
    if missing_lower in SKILL_GRAPH:
        related_in_graph = set(SKILL_GRAPH[missing_lower])

    # Also check reverse: which skills in the graph list the missing skill as related
    for skill, related_list in SKILL_GRAPH.items():
        if missing_lower in [r.lower() for r in related_list]:
            related_in_graph.add(skill)

    # Check which related skills are in the resume
    found_related = []
    for related in related_in_graph:
        if related.lower() in resume_lower:
            found_related.append(related)

    # Determine recommendation
    if len(found_related) >= 3:
        recommendation = "partial"
        confidence = 0.7
        reason = f"Multiple related skills found ({', '.join(found_related[:5])}). Candidate likely has some exposure to {missing_skill}."
    elif len(found_related) >= 1:
        recommendation = "partial"
        confidence = 0.5
        reason = f"Some related skills found ({', '.join(found_related)}). Candidate may have indirect exposure to {missing_skill}."
    else:
        recommendation = "missing"
        confidence = 0.85
        reason = f"No related skills found for {missing_skill}. Likely a genuine gap."

    return json.dumps({
        "missing_skill": missing_skill,
        "related_skills_checked": sorted(related_in_graph),
        "related_skills_found_in_resume": sorted(found_related),
        "recommendation": recommendation,
        "confidence": confidence,
        "reason": reason,
        "note": (
            f"This tool suggests '{recommendation}' for '{missing_skill}'. "
            "Remember: related skills can upgrade 'missing' to 'partial' but NEVER to 'met'. "
            "Only direct, explicit evidence counts as 'met'."
        )
    })


def _score_requirement(data: dict) -> str:
    return json.dumps({
        "requirement": data["requirement"],
        "category": data["category"],
        "resume_snippet": data["resume_text"][:2000],
        "instruction": "Search the resume text carefully for evidence of this requirement. Be strict — only mark as 'met' if there is clear, specific, unambiguous proof."
    })


def _search_web(query: str) -> str:
    try:
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=5) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        snippets = re.findall(r'class="result__snippet">(.*?)</a>', html, re.DOTALL)
        clean = [re.sub(r'<[^>]+>', '', s).strip() for s in snippets[:3]]
        if clean:
            return json.dumps({"results": clean})
        return json.dumps({"results": [], "note": "No results found"})
    except Exception as e:
        return json.dumps({"error": str(e), "note": "Web search failed, proceed without it"})


def _critique_analysis(data: dict) -> str:
    scored = data["scored_requirements"]
    proposed = data["proposed_score"]

    must_haves = [r for r in scored if r["category"] == "must_have"]
    nice_to_haves = [r for r in scored if r["category"] == "nice_to_have"]

    def count_status(reqs):
        met = sum(1 for r in reqs if r["status"] == "met")
        partial = sum(1 for r in reqs if r["status"] == "partial")
        missing = sum(1 for r in reqs if r["status"] == "missing")
        return met, partial, missing

    mh_met, mh_partial, mh_missing = count_status(must_haves)
    nth_met, nth_partial, nth_missing = count_status(nice_to_haves)

    mh_total = len(must_haves)
    nth_total = len(nice_to_haves)

    if mh_total > 0:
        mh_score = ((mh_met * 1.0 + mh_partial * 0.35) / mh_total) * 75
    else:
        mh_score = 75

    if nth_total > 0:
        nth_score = ((nth_met * 1.0 + nth_partial * 0.35) / nth_total) * 25
    else:
        nth_score = 0

    calculated_score = round(mh_score + nth_score)

    if mh_missing >= 1:
        calculated_score = min(calculated_score, 70)
    if mh_missing >= 2:
        calculated_score = min(calculated_score, 52)
    if mh_missing >= 3:
        calculated_score = min(calculated_score, 38)
    if mh_missing >= 4:
        calculated_score = min(calculated_score, 28)

    if mh_total > 0 and mh_partial > mh_total / 2:
        calculated_score = min(calculated_score, 55)

    calculated_score = max(0, min(100, calculated_score))

    critique = {
        "stats": {
            "must_have": {"met": mh_met, "partial": mh_partial, "missing": mh_missing, "total": mh_total},
            "nice_to_have": {"met": nth_met, "partial": nth_partial, "missing": nth_missing, "total": nth_total},
            "total": len(scored)
        },
        "calculated_score": calculated_score,
        "proposed_score": proposed,
        "checks": []
    }

    if abs(proposed - calculated_score) > 8:
        critique["checks"].append(
            f"MANDATORY: Your proposed score ({proposed}) deviates too far from the calculated score ({calculated_score}). "
            f"You MUST use {calculated_score} as your final score. The formula: must-haves worth 75%, nice-to-haves 25%, "
            f"met=full credit, partial=35% credit, missing=0. Penalties for missing must-haves."
        )
    else:
        critique["checks"].append(f"Proposed score ({proposed}) is within range of calculated score ({calculated_score}). Acceptable.")

    met_with_no_evidence = [r["requirement"] for r in scored if r["status"] == "met" and not r.get("evidence")]
    if met_with_no_evidence:
        critique["checks"].append(
            f"MANDATORY: These are marked 'met' but have NO evidence — downgrade them to 'partial' or 'missing' "
            f"and recalculate: {met_with_no_evidence}"
        )

    partial_with_no_evidence = [r["requirement"] for r in scored if r["status"] == "partial" and not r.get("evidence")]
    if partial_with_no_evidence:
        critique["checks"].append(
            f"These are marked 'partial' but have no evidence — consider downgrading to 'missing': {partial_with_no_evidence}"
        )

    if mh_missing > 0:
        missing_list = [r["requirement"] for r in must_haves if r["status"] == "missing"]
        critique["checks"].append(f"Missing {mh_missing} must-have(s): {missing_list}. These are deal-breakers for most hiring managers.")

    critique["checks"].append(
        f"FINAL SCORE GUIDANCE: Use {calculated_score} (or within +/-5). "
        f"Breakdown: {mh_met}/{mh_total} must-haves met, {mh_partial} partial, {mh_missing} missing. "
        f"{nth_met}/{nth_total} nice-to-haves met."
    )

    return json.dumps(critique)


def _generate_rewrites(data: dict) -> str:
    return json.dumps({
        "resume_text": data["resume_text"][:2000],
        "gaps": data["gaps"],
        "instruction": "For each gap, find a resume line that could be rewritten to better address it, or suggest a new line. Use STAR format with metrics."
    })
