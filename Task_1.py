import io
import os
from typing import Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from groq import Groq
from pydantic import BaseModel, Field
from pypdf import PdfReader

## Loading groq api key from .env
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing in .env")

client = Groq(api_key=api_key)

app = FastAPI(
    title="Resume Analyzer API (Groq)",
    description="Analyzes a resume against a job description using Groq and returns a structured match score.",
    version="1.0.0",
)

## Validation constants
MAX_FILE_SIZE = 2 * 1024 * 1024  
ALLOWED_TYPES = {"application/pdf", "text/plain"}

## Groq pricing per 1M tokens for openai/gpt-oss-20b (USD)
MODEL_ID = "openai/gpt-oss-20b"
INPUT_COST_PER_1M = 0.17
OUTPUT_COST_PER_1M = 0.36


## Structured Output & Response Models (populates /docs examples)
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
    prompt_tokens: int = Field(..., examples=[420])
    completion_tokens: int = Field(..., examples=[95])
    total_tokens: int = Field(..., examples=[515])
    estimated_cost_usd: float = Field(..., examples=[0.000106])


class AnalyzeResponse(AnalysisResult):
    usage: UsageMetrics


## Helper to extract text from PDF or TXT
def extract_text(file_bytes: bytes, content_type: str) -> str:
    if content_type == "text/plain":
        return file_bytes.decode("utf-8", errors="ignore")
    if content_type == "application/pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return ""


## Helper to build a strict JSON schema compatible with Groq
def get_strict_schema(model_cls: type[BaseModel]) -> dict:
    schema = model_cls.model_json_schema()
    schema["additionalProperties"] = False
    return schema


## Health Check Endpoint
@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok"}


## Main Analyzer Endpoint
@app.post("/analyze", response_model=AnalyzeResponse, tags=["Analyzer"])
async def analyze_resume(
    job_description: str = Form(
        ...,
        min_length=10,
        description="The target job description.",
        examples=["Looking for a Backend Developer skilled in Python, FastAPI, SQL, and Docker."],
    ),
    resume_text: Optional[str] = Form(
        None,
        description="Paste resume text directly (optional if uploading a file).",
        examples=["Jane Doe. Backend Engineer with 3 years of Python, FastAPI, and PostgreSQL experience."],
    ),
    resume_file: Optional[UploadFile] = File(
        None,
        description="Upload a .pdf or .txt resume (max 2MB).",
    ),
):
    # Validate that at least one resume input is provided
    if not resume_file and not resume_text:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'resume_file' or 'resume_text'.",
        )

    final_resume_text = ""

    # Validate file type and size if a file is uploaded
    if resume_file:
        if resume_file.content_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{resume_file.content_type}'. Only PDF and TXT are allowed.",
            )

        contents = await resume_file.read()
        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File too large. Maximum allowed size is 2MB.",
            )

        final_resume_text = extract_text(contents, resume_file.content_type).strip()
    else:
        final_resume_text = resume_text.strip()

    if not final_resume_text:
        raise HTTPException(
            status_code=422,
            detail="Could not extract readable text from the provided resume.",
        )

    ## Call Groq with Strict Structured Outputs
    try:
        completion = client.chat.completions.create(
            model=MODEL_ID,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert technical recruiter. Compare the resume against the job description. "
                        "Extract the candidate's name, assign a fit score (0-100), list matched and missing skills, "
                        "and provide a concise 1-2 sentence reasoning."
                    ),
                },
                {
                    "role": "user",
                    "content": f"JOB DESCRIPTION:\n{job_description}\n\nRESUME:\n{final_resume_text}",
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
    except Exception:
        # Generic error message ensures GROQ_API_KEY or internal details never leak
        raise HTTPException(status_code=502, detail="AI analysis service failed.")

    ## Parse structured JSON output
    raw_content = completion.choices[0].message.content
    parsed = AnalysisResult.model_validate_json(raw_content)

    ## Calculate token usage and estimated cost
    usage = completion.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    total_tokens = usage.total_tokens if usage else (prompt_tokens + completion_tokens)

    estimated_cost = (
        (prompt_tokens / 1_000_000) * INPUT_COST_PER_1M
        + (completion_tokens / 1_000_000) * OUTPUT_COST_PER_1M
    )

    return AnalyzeResponse(
        **parsed.model_dump(),
        usage=UsageMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=round(estimated_cost, 6),
        ),
    )
