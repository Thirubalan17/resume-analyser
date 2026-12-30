import asyncio
import io
import logging
import os
import time
import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from groq import APIConnectionError, APIError, APITimeoutError, AsyncGroq, RateLimitError
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader

# 1. Load secrets safely
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing in .env")

# AsyncGroq client for non-blocking calls & concurrency
client = AsyncGroq(api_key=api_key)

## Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("analyzer")

app = FastAPI(
    title="Resume Analyzer API (Groq - Production Ready)",
    version="2.0.0",
)

## Constants & Limits
MAX_FILE_SIZE = 2 * 1024 * 1024  
MAX_RESUME_TOKENS = 4000        
ALLOWED_TYPES = {"application/pdf", "text/plain"}

MODEL_ID = "openai/gpt-oss-20b"

LLM_TIMEOUT_SEC =     15       
MAX_RETRIES = 2                  
BATCH_CONCURRENCY = 3            

INPUT_COST_PER_1M = 0.17
OUTPUT_COST_PER_1M = 0.36


## Middleware: Request ID & Access Logging
@app.middleware("http")
async def add_request_id_logging(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()

    logger.info(f"[{request_id}] -> {request.method} {request.url.path}")
    response = await call_next(request)

    duration_ms = round((time.perf_counter() - start) * 1000, 1)
    response.headers["X-Request-ID"] = request_id
    logger.info(f"[{request_id}] <- {response.status_code} ({duration_ms}ms)")
    return response


## Pydantic Schemas
class AnalysisResult(BaseModel):
    candidate_name: str = Field(..., examples=["Jane Doe"])
    score: int = Field(..., ge=0, le=100, examples=[78])
    matched_skills: list[str] = Field(..., examples=[["Python", "FastAPI", "SQL"]])
    missing_skills: list[str] = Field(..., examples=[["Docker", "AWS"]])
    reasoning: str = Field(
        ...,
        examples=["Strong Python and API background, but lacks cloud deployment experience."],
    )


class UsageMetrics(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class AnalyzeResponse(AnalysisResult):
    request_id: str
    usage: UsageMetrics


class BatchItemResult(BaseModel):
    filename: str
    status: str 
    data: Optional[AnalyzeResponse] = None
    error: Optional[str] = None


# Helpers
def estimate_tokens(text: str) -> int:
    
    return len(text) // 4


def extract_text(file_bytes: bytes, content_type: str) -> str:
    if content_type == "text/plain":
        return file_bytes.decode("utf-8", errors="ignore")
    if content_type == "application/pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return ""


def get_strict_schema(model_cls: type[BaseModel]) -> dict:
    schema = model_cls.model_json_schema()
    schema["additionalProperties"] = False
    return schema


## Core LLM Helper with Timeout + Retry + Error Mapping
async def call_groq_with_retry(
    job_description: str, resume_text: str, request_id: str
) -> AnalyzeResponse:
    last_status = 502
    last_message = "AI service returned an invalid response. Please try again."

    for attempt in range(1, MAX_RETRIES + 2):
        try:
            logger.info(f"[{request_id}] Calling Groq (attempt {attempt})...")
            completion = await client.chat.completions.create(
                model=MODEL_ID,
                temperature=0.0,  # <-- Changed from 0.2 to 0.0 for deterministic output
                timeout=LLM_TIMEOUT_SEC,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert technical recruiter. Compare the resume against the job description.\n"
                            "Rules:\n"
                            "1. Extract 'matched_skills' (required by the job description AND present in the resume) "
                            "and 'missing_skills' (required by the job description but absent from the resume).\n"
                            "2. Calculate 'score' strictly using this formula: "
                            "round((number of matched_skills / total required skills in job description) * 100). "
                            "Do not guess or add subjective bonus points.\n"
                            "3. Provide a concise 1-2 sentence reasoning."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"JOB DESCRIPTION:\n{job_description}\n\nRESUME:\n{resume_text}",
                    },
                ],

                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "resume_analysis",
                        "strict": True,
                        "schema": get_strict_schema(AnalysisResult),
                    },
                },
            )

            raw_content = completion.choices[0].message.content or ""
            parsed = AnalysisResult.model_validate_json(raw_content)

            usage = completion.usage
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else (prompt_tokens + completion_tokens)
            cost = (
                (prompt_tokens / 1_000_000) * INPUT_COST_PER_1M
                + (completion_tokens / 1_000_000) * OUTPUT_COST_PER_1M
            )

            return AnalyzeResponse(
                request_id=request_id,
                **parsed.model_dump(),
                usage=UsageMetrics(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    estimated_cost_usd=round(cost, 6),
                ),
            )

        except APITimeoutError:
            logger.warning(f"[{request_id}] Attempt {attempt} timed out.")
            last_status = 503
            last_message = "The AI service timed out. Please try again shortly."

        except RateLimitError:
            logger.warning(f"[{request_id}] Attempt {attempt} hit Groq rate limit.")
            last_status = 503
            last_message = "The AI service is temporarily busy (rate limited). Please try again in a moment."

        except (ValidationError, ValueError):
            logger.warning(f"[{request_id}] Attempt {attempt} returned invalid JSON.")
            last_status = 502
            last_message = "The AI service returned a malformed response. Please try again."

        except (APIConnectionError, APIError) as e:
            logger.error(f"[{request_id}] Attempt {attempt} upstream API error: {type(e).__name__}")
            last_status = 502
            last_message = "Upstream AI provider error. Please try again later."

        # Short backoff before retrying
        if attempt <= MAX_RETRIES:
            await asyncio.sleep(0.5 * attempt)

    raise HTTPException(status_code=last_status, detail=last_message)


## Endpoints
@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse, tags=["Analyzer"])
async def analyze_resume(
    request: Request,
    job_description: str = Form(..., min_length=10),
    resume_text: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
):
    req_id = request.state.request_id

    if not resume_file and not resume_text:
        raise HTTPException(status_code=400, detail="Provide either 'resume_file' or 'resume_text'.")

    if resume_file:
        if resume_file.content_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{resume_file.content_type}'. Only PDF and TXT are allowed.",
            )
        contents = await resume_file.read()
        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail="File too large. Maximum allowed size is 2MB.")
        final_text = extract_text(contents, resume_file.content_type).strip()
    else:
        final_text = resume_text.strip()

    if not final_text:
        raise HTTPException(status_code=422, detail="Could not extract readable text from the resume.")

    # Reject resumes exceeding the token limit with 413
    est_tokens = estimate_tokens(final_text)
    if est_tokens > MAX_RESUME_TOKENS:
        logger.warning(f"[{req_id}] Rejected resume: ~{est_tokens} tokens > {MAX_RESUME_TOKENS}")
        raise HTTPException(
            status_code=413,
            detail=f"Resume is too long (~{est_tokens} tokens). Maximum allowed is {MAX_RESUME_TOKENS} tokens.",
        )

    return await call_groq_with_retry(job_description, final_text, req_id)


## BONUS: Batch Endpoint with Concurrency Limit
@app.post("/analyze-batch", response_model=list[BatchItemResult], tags=["Analyzer"])
async def analyze_batch(
    request: Request,
    job_description: str = Form(..., min_length=10),
    resume_files: list[UploadFile] = File(..., description="Upload multiple PDF/TXT resumes"),
):
    req_id = request.state.request_id
    semaphore = asyncio.Semaphore(BATCH_CONCURRENCY)  # Limits concurrent Groq calls

    async def process_single_file(file: UploadFile) -> BatchItemResult:
        async with semaphore:
            try:
                if file.content_type not in ALLOWED_TYPES:
                    return BatchItemResult(
                        filename=file.filename or "unknown",
                        status="error",
                        error=f"Unsupported file type '{file.content_type}'.",
                    )

                contents = await file.read()
                if len(contents) > MAX_FILE_SIZE:
                    return BatchItemResult(
                        filename=file.filename or "unknown",
                        status="error",
                        error="File exceeds 2MB limit.",
                    )

                text = extract_text(contents, file.content_type).strip()
                if not text:
                    return BatchItemResult(
                        filename=file.filename or "unknown",
                        status="error",
                        error="No readable text found.",
                    )

                if estimate_tokens(text) > MAX_RESUME_TOKENS:
                    return BatchItemResult(
                        filename=file.filename or "unknown",
                        status="error",
                        error=f"Resume exceeds {MAX_RESUME_TOKENS} token limit.",
                    )

                result = await call_groq_with_retry(job_description, text, req_id)
                return BatchItemResult(
                    filename=file.filename or "unknown",
                    status="success",
                    data=result,
                )
            except HTTPException as exc:
                return BatchItemResult(
                    filename=file.filename or "unknown",
                    status="error",
                    error=exc.detail,
                )

    tasks = [process_single_file(f) for f in resume_files]
    return await asyncio.gather(*tasks)