import asyncio
import json
from Task_2 import call_groq_with_retry

JOB_DESCRIPTION = (
    "Backend Engineer needed with strong Python, FastAPI, PostgreSQL, Docker, "
    "AWS, Redis, and Git experience."
)

# Golden Dataset of 8 Resumes with Ground-Truth Expected Matched Skills
GOLDEN_SET = [
    {
        "id": 1,
        "resume": "Arun Kumar. 4 yrs in Python, FastAPI, PostgreSQL, and Git.",
        "expected_skills": {"python", "fastapi", "postgresql", "git"},
    },
    {
        "id": 2,
        "resume": "Priya Nair. DevOps & Cloud engineer skilled in Docker, AWS, and Git.",
        "expected_skills": {"docker", "aws", "git"},
    },
    {
        "id": 3,
        "resume": "Rahul Sharma. Full-stack dev with Python, Django, React, and PostgreSQL.",
        "expected_skills": {"python", "postgresql"},
    },
    {
        "id": 4,
        "resume": "Meera Iyer. Backend specialist: Python, FastAPI, Redis, Docker, AWS, Git.",
        "expected_skills": {"python", "fastapi", "redis", "docker", "aws", "git"},
    },
    {
        "id": 5,
        "resume": "Vikram Das. Frontend engineer skilled in JavaScript, React, HTML, CSS.",
        "expected_skills": set(),
    },
    {
        "id": 6,
        "resume": "Sneha Menon. Data & API dev: Python, FastAPI, Postgres, Redis.",
        "expected_skills": {"python", "fastapi", "postgresql", "redis"},
    },
    {
        "id": 7,
        "resume": "Karthik R. Systems engineer experienced with AWS, Docker, and Redis.",
        "expected_skills": {"aws", "docker", "redis"},
    },
    {
        "id": 8,
        "resume": "Ananya S. Software engineer using Python, Git, and AWS Lambda.",
        "expected_skills": {"python", "git", "aws"},
    },
]

# Normalize common skill aliases so "Postgres" == "PostgreSQL"
ALIASES = {"postgres": "postgresql", "aws lambda": "aws", "golang": "go"}

def normalize(skills: list[str]) -> set[str]:
    cleaned = set()
    for s in skills:
        key = s.strip().lower()
        cleaned.add(ALIASES.get(key, key))
    return cleaned

async def evaluate():
    tp = fp = fn = 0
    score_diffs = []

    for item in GOLDEN_SET:
        # Run twice to measure score consistency
        run1 = await call_groq_with_retry(JOB_DESCRIPTION, item["resume"], f"eval-{item['id']}-r1")
        run2 = await call_groq_with_retry(JOB_DESCRIPTION, item["resume"], f"eval-{item['id']}-r2")

        pred = normalize(run1.matched_skills)
        truth = item["expected_skills"]

        tp += len(pred & truth)
        fp += len(pred - truth)
        fn += len(truth - pred)
        score_diffs.append(abs(run1.score - run2.score))

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    avg_score_diff = sum(score_diffs) / len(score_diffs)

    print(f"Skill Extraction Precision: {precision:.2f}")
    print(f"Skill Extraction Recall:    {recall:.2f}")
    print(f"Avg Score Diff (2 runs):    {avg_score_diff:.2f} points")

if __name__ == "__main__":
    asyncio.run(evaluate())
