"""Tools the agents can call."""

import functools
import json
import re
import sys
from datetime import date
from pathlib import Path

from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent
MOCK_DIR = ROOT / "mock_data"

COURSE_ALIASES = {
    "os": "CSE321",
    "operatingsystems": "CSE321",
    "db": "CSE322",
    "database": "CSE322",
    "databases": "CSE322",
    "databasesystems": "CSE322",
    "networks": "CSE323",
    "networking": "CSE323",
    "computernetworks": "CSE323",
}

NUMBER_WORDS = {"first": "1", "second": "2", "third": "3", "one": "1", "two": "2", "three": "3"}

UNAVAILABLE = "The university records are not available right now. Please try again later."


def load(name):
    """Read one mock data file, for example load("grades")."""
    with open(MOCK_DIR / f"{name}.json") as f:
        return json.load(f)


def today():
    return date.today()


def find_course(text, courses):
    """"cse 321", "CSE321" or "the Operating Systems course" -> "CSE321". None if unknown."""
    text = str(text).lower()

    match = re.search(r"cse[\s-]*(\d{3})", text)
    if match:
        code = "CSE" + match.group(1)
        return code if code in courses else None

    text = re.sub(r"\b(the|course|class)\b", "", text)
    key = re.sub(r"[^a-z]", "", text)
    return COURSE_ALIASES.get(key)


def find_assessment(text):
    """"Assignment 2", "hw2" or "the final exam" -> "assignment_2", "final". None if unknown."""
    words = re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()
    words = [NUMBER_WORDS.get(word, word) for word in words]
    joined = "".join(words)

    number = re.search(r"\d+", joined)
    if re.search(r"assignment|homework|hw|^a\d+$", joined):
        if number and number.group() in ("1", "2", "3"):
            return f"assignment_{number.group()}"
        return None
    if "midterm" in joined:
        return "midterm"
    if "project" in joined:
        return "project"
    if "final" in joined:
        return "final"
    return None


def course_label(code, courses):
    return f"{code} ({courses[code]['name']})"


def unknown_course(text, courses):
    known = ", ".join(course_label(code, courses) for code in courses)
    return f"Unknown course '{text}'. The supported courses are: {known}."


def unknown_assessment(text):
    return (f"Unknown assessment '{text}'. The assessments are: assignment_1, assignment_2, "
            "assignment_3, midterm, project and final.")


def show(number):
    """9.0 -> "9", 8.5 -> "8.5"."""
    return f"{number:g}"


def describe_date(iso_date):
    """"2026-10-24" -> "Saturday, 24 October 2026 (in 23 days)"."""
    day = date.fromisoformat(iso_date)
    days_left = (day - today()).days
    if days_left > 1:
        when = f"in {days_left} days"
    elif days_left == 1:
        when = "tomorrow"
    elif days_left == 0:
        when = "today"
    elif days_left == -1:
        when = "yesterday"
    else:
        when = f"{-days_left} days ago"
    return f"{day.strftime('%A')}, {day.day} {day.strftime('%B %Y')} ({when})"


def never_raises(function):
    """Wrap a tool so that an unexpected error becomes a sentence, not a crash."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            print(f"[tool] {function.__name__} failed: {type(error).__name__}: {error}", file=sys.stderr)
            return UNAVAILABLE
    return wrapper


@tool
@never_raises
def check_grade(student_id: str, course: str, assessment: str = "all") -> str:
    """Look up a student's mark from the university records.

    Args:
        student_id: the student's seven-digit ID, for example "2025001".
        course: the course code: "CSE321", "CSE322" or "CSE323".
        assessment: one of "assignment_1", "assignment_2", "assignment_3", "midterm",
            "project", "final". Use "all" for every mark in the course and the total so far.
    """
    try:
        courses = load("courses")
        grades = load("grades")
    except (OSError, ValueError):
        return UNAVAILABLE

    student_id = str(student_id).strip()
    if student_id not in grades:
        return (f"No student with ID '{student_id}' was found. "
                "Please check the ID: it has seven digits, for example 2025001.")

    code = find_course(course, courses)
    if code is None:
        return unknown_course(course, courses)

    if code not in grades[student_id]:
        enrolled = ", ".join(grades[student_id])
        return (f"Student {student_id} is not enrolled in {course_label(code, courses)}. "
                f"They are enrolled in: {enrolled}.")

    marks = grades[student_id][code]
    max_marks = courses[code]["max_marks"]

    if str(assessment).strip().lower() == "all":
        lines = [f"Marks for student {student_id} in {course_label(code, courses)}:"]
        earned = possible = 0
        for name, mark in marks.items():
            if mark is None:  # null in the file = not graded yet
                lines.append(f"- {name}: not graded yet (out of {max_marks[name]})")
            else:
                lines.append(f"- {name}: {show(mark)} out of {max_marks[name]}")
                earned += mark
                possible += max_marks[name]
        if possible:
            lines.append(f"Total so far: {show(earned)} out of {possible} "
                         f"({earned / possible:.0%} of the graded work).")
        return "\n".join(lines)

    name = find_assessment(assessment)
    if name is None:
        return unknown_assessment(assessment)

    mark = marks[name]
    if mark is None:
        return (f"The {code} {name} for student {student_id} has not been graded yet. "
                f"It will be marked out of {max_marks[name]}.")
    return f"Student {student_id} scored {show(mark)} out of {max_marks[name]} on the {code} {name}."


@tool
@never_raises
def get_enrolled_courses(student_id: str) -> str:
    """List the courses a student is enrolled in this semester.

    Use it when the student asks which courses they are taking, or asks about
    their marks without naming a course.

    Args:
        student_id: the student's seven-digit ID, for example "2025001".
    """
    try:
        courses = load("courses")
        grades = load("grades")
    except (OSError, ValueError):
        return UNAVAILABLE

    student_id = str(student_id).strip()
    if student_id not in grades:
        return (f"No student with ID '{student_id}' was found. "
                "Please check the ID: it has seven digits, for example 2025001.")

    enrolled = [course_label(code, courses) for code in grades[student_id]]
    return (f"Student {student_id} is enrolled in {len(enrolled)} courses this semester: "
            f"{' and '.join(enrolled)}. The records cover this semester only, so courses "
            "completed in earlier semesters are not available here.")


@tool
@never_raises
def check_deadline(course: str, assessment: str = "all") -> str:
    """Look up the due date of an assignment or project, or the date of an exam.

    Args:
        course: the course code: "CSE321", "CSE322" or "CSE323".
        assessment: one of "assignment_1", "assignment_2", "assignment_3", "midterm",
            "project", "final". Use "all" for every date in the course.
    """
    try:
        courses = load("courses")
        deadlines = load("deadlines")
    except (OSError, ValueError):
        return UNAVAILABLE

    code = find_course(course, courses)
    if code is None:
        return unknown_course(course, courses)

    dates = deadlines[code]

    if str(assessment).strip().lower() == "all":
        lines = [f"Dates for {course_label(code, courses)}, earliest first:"]
        for name, iso_date in sorted(dates.items(), key=lambda item: item[1]):
            lines.append(f"- {name}: {describe_date(iso_date)}")
        return "\n".join(lines)

    name = find_assessment(assessment)
    if name is None:
        return unknown_assessment(assessment)

    if name in ("midterm", "final"):
        return f"The {code} {name} exam is on {describe_date(dates[name])}."
    return f"The {code} {name} is due on {describe_date(dates[name])}."


@tool
@never_raises
def get_course_materials(course: str) -> str:
    """List the lectures, labs and tutorials of a course, with the topic of each.

    Args:
        course: the course code: "CSE321", "CSE322" or "CSE323".
    """
    try:
        courses = load("courses")
        materials = load("materials")
    except (OSError, ValueError):
        return UNAVAILABLE

    code = find_course(course, courses)
    if code is None:
        return unknown_course(course, courses)

    lines = [f"Materials for {course_label(code, courses)}:"]
    for name, title in materials[code].items():
        lines.append(f"- {name}: {title}")
    return "\n".join(lines)


@tool
def search_docs(query: str) -> str:
    """Search the course documents: syllabi, grading policies, late and extension rules,
    exam rules, LMS troubleshooting, contacts and the FAQ.

    Args:
        query: what to look for, as a short question. Include the course code
            (for example "CSE322") when the question is about one course.
    """
    if not str(query).strip():
        return "The search needs a question. Please say what to look for."

    try:
        from rag.retriever import retrieve
        results = retrieve(query)
    except Exception:
        return "The document search is not available right now. Please try again later."

    if not results:
        return "No documents were found for that question."

    passages = []
    for number, result in enumerate(results, start=1):
        passages.append(f"[{number}] From {result['source']}:\n{result['text']}")
    return "\n\n".join(passages)


def main():
    examples = [
        (check_grade, {"student_id": "2025001", "course": "CSE321", "assessment": "assignment 2"}),
        (check_grade, {"student_id": "2025001", "course": "CSE321", "assessment": "final"}),
        (check_grade, {"student_id": "2025001", "course": "CSE323", "assessment": "midterm"}),
        (check_grade, {"student_id": "2025004", "course": "databases"}),
        (get_enrolled_courses, {"student_id": "2025004"}),
        (check_deadline, {"course": "cse 322", "assessment": "the midterm"}),
        (get_course_materials, {"course": "CSE999"}),
        (search_docs, {"query": "late penalty"}),
    ]
    for function, arguments in examples:
        print(f"\n{function.name}({arguments})")
        print(function.invoke(arguments))


if __name__ == "__main__":
    main()
