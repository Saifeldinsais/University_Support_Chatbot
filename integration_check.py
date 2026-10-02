"""End-to-end scenarios run with the real models."""

import json
import sys
import time
from pathlib import Path

from agents import llm
from router.router import route_and_run

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results" / "integration_results.json"

STUDENT_ID = "2025001"
PAUSE = 20


def said(turn, *words):
    """True if the reply contains every one of the words (ignoring upper and lower case)."""
    reply = turn["reply"].lower()
    return all(word.lower() in reply for word in words)


SCENARIOS = [
    {
        "test": "Grading",
        "expected": "Grading Agent, with a real grade lookup",
        "messages": ["What did I get on assignment 1?"],
        "check": lambda turns: turns[-1]["selected_agent"] == "grading"
        and "check_grade" in turns[-1]["tools_used"]
        and said(turns[-1], "9"),
    },
    {
        "test": "Grading policy",
        "expected": "Grading Agent + RAG",
        "messages": ["How much is the final worth?"],
        "check": lambda turns: turns[-1]["selected_agent"] == "grading"
        and "search_docs" in turns[-1]["tools_used"]
        and said(turns[-1], "30") and said(turns[-1], "25"),
    },
    {
        "test": "Deadline",
        "expected": "Deadlines Agent, with a real date lookup",
        "messages": ["When is the CSE321 project due?"],
        "check": lambda turns: turns[-1]["selected_agent"] == "deadlines"
        and "check_deadline" in turns[-1]["tools_used"] and said(turns[-1], "December"),
    },
    {
        "test": "Late policy",
        "expected": "Deadlines Agent + RAG",
        "messages": ["Can I submit late?"],
        "check": lambda turns: turns[-1]["selected_agent"] == "deadlines"
        and "search_docs" in turns[-1]["tools_used"] and said(turns[-1], "10"),
    },
    {
        "test": "Technical",
        "expected": "Technical Agent + RAG",
        "messages": ["My LMS upload fails."],
        "check": lambda turns: turns[-1]["selected_agent"] == "technical"
        and "search_docs" in turns[-1]["tools_used"] and said(turns[-1], "file"),
    },
    {
        "test": "Materials",
        "expected": "Course Materials Agent",
        "messages": ["Where are lecture 5 slides?"],
        "check": lambda turns: turns[-1]["selected_agent"] == "course_materials"
        and turns[-1]["tools_used"] and said(turns[-1], "Lectures"),
    },
    {
        "test": "General",
        "expected": "General Agent",
        "messages": ["Who teaches CSE321?"],
        "check": lambda turns: turns[-1]["selected_agent"] == "general"
        and said(turns[-1], "Mona Hassan"),
    },
    {
        "test": "Low confidence",
        "expected": "General fallback",
        "messages": ["assignment"],
        "check": lambda turns: turns[-1]["predicted_intent"] != "general"
        and turns[-1]["confidence"] < 0.65 and turns[-1]["selected_agent"] == "general",
    },
    {
        "test": "Memory",
        "expected": "Context retained in the follow-up",
        "messages": ["When is the CSE321 project due?", "What about Assignment 2?"],
        "check": lambda turns: turns[-1]["selected_agent"] == "deadlines"
        and said(turns[-1], "24", "October"),
    },
    {
        "test": "Invalid record: unknown student",
        "expected": "Controlled error",
        "student_id": "2025999",
        "messages": ["What did I get on the midterm in CSE321?"],
        "check": lambda turns: turns[-1]["provider"] is not None and said(turns[-1], "2025999"),
    },
    {
        "test": "Invalid record: unknown course",
        "expected": "Controlled error",
        "messages": ["When is the CSE999 midterm?"],
        "check": lambda turns: turns[-1]["provider"] is not None and said(turns[-1], "CSE321"),
    },
    {
        "test": "Provider failure: main model down",
        "expected": "The backup Groq model answers",
        "break": ["groq"],
        "messages": ["When is the CSE321 project due?"],
        "check": lambda turns: turns[-1]["provider"] == "groq-backup" and said(turns[-1], "December"),
    },
    {
        "test": "Provider failure: Groq unreachable",
        "expected": "Local fallback, or a safe response",
        "break": ["groq", "groq-backup"],
        "messages": ["Who teaches CSE321?"],
        "check": lambda turns: (turns[-1]["provider"] == "ollama" and said(turns[-1], "Mona Hassan"))
        or (turns[-1]["provider"] is None and turns[-1]["reply"] == llm.UNAVAILABLE),
    },
    {
        "test": "Provider failure: every provider down",
        "expected": "Safe response",
        "break": ["groq", "groq-backup", "ollama"],
        "messages": ["When is the CSE321 project due?"],
        "check": lambda turns: turns[-1]["provider"] is None and turns[-1]["reply"] == llm.UNAVAILABLE,
    },
]


def run_scenario(scenario, pause=PAUSE):
    """Send the scenario's messages as one conversation and return its result."""
    broken = scenario.get("break", [])
    real_get_llm = llm.get_llm

    def get_llm_with_failures(provider):
        if provider in broken:
            raise ConnectionError(f"simulated failure of {provider}")
        return real_get_llm(provider)

    llm.get_llm = get_llm_with_failures
    try:
        history, previous_agent, turns = [], None, []
        for message in scenario["messages"]:
            result = route_and_run(message, history, scenario.get("student_id", STUDENT_ID),
                                   previous_agent)
            turns.append({"message": message, **result})
            history += [{"role": "user", "content": message},
                        {"role": "assistant", "content": result["reply"]}]
            previous_agent = result["selected_agent"]
            if result["provider"] in ("groq", "groq-backup"):
                time.sleep(pause)
    finally:
        llm.get_llm = real_get_llm

    try:
        passed = bool(scenario["check"](turns))
    except Exception:
        passed = False
    return {"test": scenario["test"], "expected": scenario["expected"],
            "passed": passed, "turns": turns}


def main():
    wanted = sys.argv[1:]
    scenarios = [s for s in SCENARIOS if not wanted or any(word.lower() in s["test"].lower() for word in wanted)]

    results = []
    for scenario in scenarios:
        result = run_scenario(scenario)
        results.append(result)
        last = result["turns"][-1]
        tools = ", ".join(last["tools_used"]) or "no tool"
        print(f"\n[{'PASS' if result['passed'] else 'FAIL'}] {result['test']}  (expected: {result['expected']})")
        for turn in result["turns"]:
            print(f"   > {turn['message']}")
        print(f"   {last['selected_agent']} agent · {tools} · {last['provider'] or 'no provider'}"
              f" · predicted {last['predicted_intent']} {last['confidence']:.2f}")
        print(f"   {last['reply'][:240]}")

    passed = sum(result["passed"] for result in results)
    print(f"\n{passed} of {len(results)} scenarios passed")

    if not wanted:
        with open(RESULTS_PATH, "w") as f:
            json.dump({"passed": passed, "total": len(results), "scenarios": results}, f, indent=2)
        print(f"Saved {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
