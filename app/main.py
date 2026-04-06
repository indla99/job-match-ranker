import json
import secrets
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, StreamingResponse

from app.analyzer import run_analysis, run_analysis_streaming
from app.config import settings
from app.database import (
    delete_analysis, get_analysis, get_comparison, init_db,
    list_analyses, list_comparisons, save_analysis, save_comparison,
)
from app.models import (
    AnalysisListItem, AnalysisResult, CompareJobInput, CompareJobResult,
    CompareListItem, CompareResult,
)
from app.parser import extract_text_from_pdf
from app.scraper import scrape_job_posting


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Job Match Ranker", version="1.0.0", lifespan=lifespan)
app.state.limiter = limiter


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Optional API key auth. If APP_API_KEY is set in env, all POST/DELETE
    requests must include X-API-Key header or api_key query param.
    GET / (frontend) and GET endpoints are open."""

    async def dispatch(self, request: Request, call_next):
        if not settings.APP_API_KEY:
            return await call_next(request)

        if request.method == "GET":
            return await call_next(request)

        api_key = (
            request.headers.get("X-API-Key")
            or request.query_params.get("api_key")
        )
        if not api_key or not secrets.compare_digest(api_key, settings.APP_API_KEY):
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
            )

        return await call_next(request)


app.add_middleware(APIKeyMiddleware)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded. Max 10 requests per minute."},
    )


def _resolve_job_description(job_description: Optional[str], job_url: Optional[str]) -> str:
    if job_url and job_url.strip():
        try:
            return scrape_job_posting(job_url.strip())
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to fetch job URL: {e}")

    if job_description and len(job_description.strip()) >= 10:
        return job_description

    raise HTTPException(
        status_code=400,
        detail="Provide a job description (min 10 chars) or a job URL.",
    )


def _resolve_resume(resume_text: Optional[str], resume_file: Optional[UploadFile], file_bytes: Optional[bytes]) -> str:
    if file_bytes and resume_file and resume_file.filename:
        if resume_file.filename.lower().endswith(".pdf"):
            try:
                return extract_text_from_pdf(file_bytes)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {e}")
        else:
            text = file_bytes.decode("utf-8", errors="replace")
            if text.strip():
                return text

    if resume_text and resume_text.strip():
        return resume_text

    raise HTTPException(
        status_code=400,
        detail="Resume text is required. Provide resume_text or upload a resume_file.",
    )


@app.post("/analyze/stream")
@limiter.limit("10/minute")
async def analyze_stream(
    request: Request,
    job_description: Optional[str] = Form(None),
    job_url: Optional[str] = Form(None),
    resume_text: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
):
    file_bytes = None
    if resume_file is not None and resume_file.filename:
        file_bytes = await resume_file.read()

    jd = _resolve_job_description(job_description, job_url)
    text = _resolve_resume(resume_text, resume_file, file_bytes)

    def event_stream():
        try:
            result_data = None
            for event in run_analysis_streaming(text, jd):
                if event["type"] == "progress":
                    yield f"data: {json.dumps(event)}\n\n"
                elif event["type"] == "result":
                    result_data = event["data"]
                    analysis = AnalysisResult(**result_data)
                    save_analysis(analysis)
                    yield f"data: {json.dumps(event)}\n\n"
            if result_data is None:
                yield f"data: {json.dumps({'type': 'error', 'message': 'Analysis produced no result'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/analyze", response_model=AnalysisResult)
@limiter.limit("10/minute")
async def analyze(
    request: Request,
    job_description: Optional[str] = Form(None),
    job_url: Optional[str] = Form(None),
    resume_text: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
):
    file_bytes = None
    if resume_file is not None and resume_file.filename:
        file_bytes = await resume_file.read()

    jd = _resolve_job_description(job_description, job_url)
    text = _resolve_resume(resume_text, resume_file, file_bytes)

    try:
        result = run_analysis(text, jd)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")

    save_analysis(result)
    return result


@app.get("/analyses", response_model=list[AnalysisListItem])
async def list_all_analyses():
    return list_analyses()


@app.get("/analyses/{analysis_id}", response_model=AnalysisResult)
async def get_single_analysis(analysis_id: str):
    result = get_analysis(analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return result


@app.delete("/analyses/{analysis_id}")
async def delete_single_analysis(analysis_id: str):
    if not delete_analysis(analysis_id):
        raise HTTPException(status_code=404, detail="Analysis not found")
    return {"detail": "Analysis deleted"}


def _resolve_job_for_compare(job: CompareJobInput) -> str:
    """Resolve a single job input to its description text. Raises on failure."""
    if job.url and job.url.strip():
        return scrape_job_posting(job.url.strip())
    if job.description and len(job.description.strip()) >= 10:
        return job.description
    raise ValueError("Provide a job description (min 10 chars) or a URL.")


@app.post("/compare", response_model=CompareResult)
@limiter.limit("10/minute")
async def compare_jobs(
    request: Request,
    job_descriptions: str = Form(...),
    resume_text: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
):
    file_bytes = None
    if resume_file is not None and resume_file.filename:
        file_bytes = await resume_file.read()

    text = _resolve_resume(resume_text, resume_file, file_bytes)

    try:
        jobs_input = [CompareJobInput(**j) for j in json.loads(job_descriptions)]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid job_descriptions JSON: {e}")

    if not jobs_input:
        raise HTTPException(status_code=400, detail="Provide at least one job description.")

    job_results: list[CompareJobResult] = []
    resume_summary = ""

    for job_input in jobs_input:
        try:
            jd_text = _resolve_job_for_compare(job_input)
            result = run_analysis(text, jd_text)
            if not resume_summary:
                resume_summary = result.summary[:120]
            job_results.append(CompareJobResult(
                job_title=job_input.title,
                job_url=job_input.url,
                overall_score=result.overall_score,
                summary=result.summary,
                top_gaps=result.skill_gaps[:3],
                top_strengths=result.strengths[:3],
            ))
        except Exception as e:
            job_results.append(CompareJobResult(
                job_title=job_input.title,
                job_url=job_input.url,
                overall_score=0,
                summary="",
                error=str(e),
            ))

    job_results.sort(key=lambda j: j.overall_score, reverse=True)

    if not resume_summary:
        resume_summary = "Resume comparison"

    comparison = CompareResult(
        resume_summary=resume_summary,
        jobs=job_results,
    )
    save_comparison(comparison)
    return comparison


@app.post("/compare/stream")
@limiter.limit("10/minute")
async def compare_jobs_stream(
    request: Request,
    job_descriptions: str = Form(...),
    resume_text: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
):
    file_bytes = None
    if resume_file is not None and resume_file.filename:
        file_bytes = await resume_file.read()

    text = _resolve_resume(resume_text, resume_file, file_bytes)

    try:
        jobs_input = [CompareJobInput(**j) for j in json.loads(job_descriptions)]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid job_descriptions JSON: {e}")

    if not jobs_input:
        raise HTTPException(status_code=400, detail="Provide at least one job description.")

    total = len(jobs_input)

    def event_stream():
        job_results: list[CompareJobResult] = []
        resume_summary = ""

        for idx, job_input in enumerate(jobs_input, 1):
            yield f"data: {json.dumps({'type': 'progress', 'step': f'Analyzing job {idx}/{total}: {job_input.title}'})}\n\n"
            try:
                jd_text = _resolve_job_for_compare(job_input)

                for event in run_analysis_streaming(text, jd_text):
                    if event["type"] == "progress":
                        step_msg = f"[{job_input.title}] {event['step']}"
                        yield f"data: {json.dumps({'type': 'progress', 'step': step_msg})}\n\n"
                    elif event["type"] == "result":
                        result = AnalysisResult(**event["data"])
                        if not resume_summary:
                            resume_summary = result.summary[:120]
                        job_results.append(CompareJobResult(
                            job_title=job_input.title,
                            job_url=job_input.url,
                            overall_score=result.overall_score,
                            summary=result.summary,
                            top_gaps=result.skill_gaps[:3],
                            top_strengths=result.strengths[:3],
                        ))
            except Exception as e:
                job_results.append(CompareJobResult(
                    job_title=job_input.title,
                    job_url=job_input.url,
                    overall_score=0,
                    summary="",
                    error=str(e),
                ))
                yield f"data: {json.dumps({'type': 'progress', 'step': f'[{job_input.title}] Error: {str(e)}'})}\n\n"

        job_results.sort(key=lambda j: j.overall_score, reverse=True)
        if not resume_summary:
            resume_summary = "Resume comparison"

        comparison = CompareResult(
            resume_summary=resume_summary,
            jobs=job_results,
        )
        save_comparison(comparison)
        yield f"data: {json.dumps({'type': 'result', 'data': comparison.model_dump()})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/comparisons", response_model=list[CompareListItem])
async def list_all_comparisons():
    return list_comparisons()


@app.get("/comparisons/{comparison_id}", response_model=CompareResult)
async def get_single_comparison(comparison_id: str):
    result = get_comparison(comparison_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Comparison not found")
    return result


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html") as f:
        return f.read()
