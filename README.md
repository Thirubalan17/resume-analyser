# Resume Analyzer API

A FastAPI service powered by Groq (`openai/gpt-oss-20b`) that evaluates a candidate's resume against a job description and returns a structured match score, matched/missing skills, reasoning, and token usage cost.

## Architecture

```text
Client (Swagger UI / PowerShell curl.exe)
        │
        ▼  POST /analyze (PDF, TXT, or raw text + Job Description)
┌────────────────────────────────────────────────────────┐
│ FastAPI Application (Task_2.py)                        │
│  1. Middleware: Assigns X-Request-ID & logs latency    │
│  2. Validation: Checks MIME type, 2MB size, 4k tokens  │
│  3. Text Extraction: pypdf (PDF) / UTF-8 decode (TXT)  │
│  4. LLM Client (AsyncGroq):                            │
│     • Timeout (15s) + Retry loop (up to 3 attempts)    │
│     • Strict JSON Schema enforcement                   │
│     • Token & USD cost calculation                     │
└────────────────────────────────────────────────────────┘
        │
        ▼  200 OK (Structured JSON) or 4xx/5xx Error
```

## Setup & Installation (Windows PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```


3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and paste your actual `GROQ_API_KEY`.

## Running the Application

Start the FastAPI server in PowerShell:
```powershell
uvicorn Task_2:app --reload
```
* **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`
* **Health Check:** `http://127.0.0.1:8000/docs`

## Example `curl.exe` Commands (PowerShell)

> **Note:** In PowerShell, use `curl.exe` instead of `curl` so Windows uses standard cURL rather than `Invoke-WebRequest`.

**Analyze resume text:**
```powershell
curl.exe -X POST "http://127.0.0.1:8000/docs" `
  -F "job_description=Looking for a Backend Engineer skilled in Python, FastAPI, PostgreSQL, and Docker." `
  -F "resume_text=Jane Doe. Backend Developer with 3 years of experience building APIs using Python, FastAPI, and PostgreSQL."
```

**Analyze a PDF resume file:**
```powershell
curl.exe -X POST "http://127.0.0.1:8000/docs" `
  -F "job_description=Looking for a Backend Engineer skilled in Python, FastAPI, PostgreSQL, and Docker." `
  -F "resume_file=@sample_resume.pdf;type=application/pdf"
```

**Example Response (`200 OK`):**
```json
{
  "candidate_name": "Jane Doe",
  "score": 75,
  "matched_skills": ["Python", "FastAPI", "PostgreSQL"],
  "missing_skills": ["Docker"],
  "reasoning": "Candidate demonstrates strong experience in Python, FastAPI, and PostgreSQL, matching 3 of the 4 required skills.",
  "request_id": "a1b2c3d4",
  "usage": {
    "prompt_tokens": 245,
    "completion_tokens": 68,
    "total_tokens": 313,
    "estimated_cost_usd": 0.000066
  }
}
```

## Running Tests & Evaluation

```powershell
## Run pytest unit tests with coverage report
pytest --cov=Task_2 --cov-report=term-missing

## Run 8-resume golden set accuracy & consistency evaluation
python evaluate.py
```

## Limitations & Fairness Note

### Known Limitations
* **Keyword & Explicit Skill Bias:** The deterministic rubric scores based on explicit skill overlap. Candidates who demonstrate equivalent capabilities indirectly without exact keywords may score lower.
* **PDF Formatting Constraints:** Scanned image-based PDFs (without embedded text) or complex multi-column layouts may fail text extraction (`422`).
* **Token Limit:** Resumes exceeding ~4,000 tokens (~16,000 characters) are rejected (`413`) to prevent context truncation and control API costs.
* **LLM Non-Determinism:** Although `temperature=0.0` and strict JSON schemas minimize variance, minor phrasing differences in reasoning can still occur across model updates.

### Fairness & Responsible Use
* **Decision-Support Only:** This tool is designed to assist human recruiters with initial screening—**never** as an automated rejection system.
* **No Demographic Scoring:** The prompt explicitly restricts evaluation to technical skills listed in the job description and ignores names, gender, age, location, or university prestige.
