"""Deterministic prerequisite / eligibility checker.

Eligibility is a *calculation* over structured data, so it is done in code,
not by the LLM: the LLM only phrases the verdict. This removes hallucinated
prerequisites, the most harmful error type in this domain.
"""
import json
import re
from functools import lru_cache

from langchain_core.tools import tool

from arag.config import settings
from arag.text import find_course_codes, normalize_ar


@lru_cache
def courses() -> dict[str, dict]:
    data = json.loads((settings.data_dir / "courses.json").read_text(encoding="utf-8"))
    return {c["code"]: c for c in data}


@lru_cache
def programs() -> dict[str, dict]:
    data = json.loads((settings.data_dir / "programs.json").read_text(encoding="utf-8"))
    return {p["code"]: p for p in data}


def name(code: str) -> str:
    """'CAI3101' -> 'English name / Arabic name' (users know courses by name, not code)."""
    c = courses().get(code)
    return f"{c['name_en']} / {c['name_ar']}" if c else code


def resolve_courses(text: str) -> list[str]:
    """Course codes mentioned by code ('CS202', 'cs 202') or by English/Arabic name."""
    found = [c for c in find_course_codes(text) if c in courses()]
    norm = normalize_ar(text)
    # longest names first so "Advanced Databases" wins over "Databases"
    by_len = sorted(courses().values(), key=lambda c: -len(c["name_en"]))
    for c in by_len:
        for name in (c["name_en"].lower(), normalize_ar(c["name_ar"])):
            if name in norm and c["code"] not in found:
                found.append(c["code"])
                norm = norm.replace(name, " ")
    return found


def resolve_program(text: str) -> str | None:
    # bare codes only as standalone upper-case tokens ("is" is an English word)
    m = re.search(r"(?<![A-Za-z])(CS|AI|IS)(?![A-Za-z0-9])", text)
    if m:
        return m.group(1)
    norm = normalize_ar(text)
    for code, p in programs().items():
        if any(len(a) > 3 and normalize_ar(a) in norm for a in p["aliases"]):
            return code
    return None


def missing_chain(code: str, completed: set[str]) -> list[str]:
    """All not-yet-passed courses needed before `code`, in a valid study order."""
    order: list[str] = []

    def visit(c):
        for p in courses()[c]["prerequisites"]:
            if p not in completed and p not in order:
                visit(p)
                order.append(p)

    visit(code)
    return order


def check(course: str, program: str | None, completed: list[str], completed_hours: int | None = None) -> dict:
    course = course.upper()
    if course not in courses():
        return {"course": course, "eligible": False, "reasons": [f"Unknown course code {course}."]}
    c = courses()[course]
    done = {x.upper() for x in completed}
    # shortcut: credits missing from the real catalog count as 3; pass completed_hours for an exact check
    hours = completed_hours if completed_hours is not None else sum(courses()[x]["credits"] or 3 for x in done if x in courses())
    reasons, ok = [], True

    if course in done:
        reasons.append(f"{name(course)} is already in the completed list.")
        ok = False
    if program and "ALL" not in c["programs"] and program not in c["programs"]:
        reasons.append(f"{name(course)} is offered to {', '.join(c['programs'])} only, not to {program}.")
        ok = False
    missing = [p for p in c["prerequisites"] if p not in done]
    if missing:
        ok = False
        reasons.append("Missing prerequisites: " + "; ".join(name(p) for p in missing) + ".")
    if hours < c["min_credit_hours"]:
        ok = False
        reasons.append(f"Requires {c['min_credit_hours']} completed credit hours; student has {hours}.")
    if ok:
        reasons.append("All prerequisites are satisfied (Article 11).")
    return {
        "course": course,
        "course_name": name(course),
        "eligible": ok,
        "prerequisites": c["prerequisites"],
        "missing_prerequisites": missing,
        "study_path": missing_chain(course, done),
        "missing_prerequisite_names": [name(p) for p in missing],
        "study_path_names": [name(p) for p in missing_chain(course, done)],
        "completed_hours": hours,
        "min_credit_hours": c["min_credit_hours"],
        "reasons": reasons,
    }


@tool
def check_prerequisites(course: str, program: str | None, completed_courses: list[str], completed_hours: int | None = None) -> dict:
    """Check whether a student may register `course` given their program and passed courses."""
    return check(course, program, completed_courses, completed_hours)
