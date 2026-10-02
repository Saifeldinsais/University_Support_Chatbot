"""The five agents: an LLM, a role prompt and a tool list each."""

import sys

from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableLambda

from agents import llm
from tools.tools import (check_deadline, check_grade, get_course_materials,
                         get_enrolled_courses, search_docs)

MAX_STEPS = 12

COMMON_RULES = """
You work for a university course support chatbot. It covers three courses only:
CSE321 Operating Systems, CSE322 Database Systems and CSE323 Computer Networks.

Rules:
- Get every fact from your tools. Never invent a mark, a date, a name or a policy.
- Give an email address, an office or a phone number only if a tool result contains it.
  Never make up contact details.
- For the student's own records (marks, enrolled courses) use only the student ID given
  below. If none is given, ask the student for their ID.
- If the tools do not give the answer, say that you do not have that information and
  suggest who to contact (the instructor, a TA or the IT help desk).
- If a tool says that a student ID, a course or an assessment was not found, tell the
  student exactly what was not found, so they can correct it.
- Use the course from the student's message. If this message does not name a course,
  use the course from earlier in the conversation.
- If no course is known and the answer depends on it: when a student ID is given, do not
  ask. Call get_enrolled_courses and answer for each of the student's courses. Ask which
  course they mean only when no student ID is given.
- The rules for late submission, extensions, makeup exams, regrades, academic integrity
  and LMS problems are the same for all three courses. Answer those without asking
  which course.
- When you call search_docs, put the course code (for example CSE322) in the query
  whenever the question is about one course.
- If the question is about these courses but outside your own subject, still answer it:
  use search_docs to find the answer. Do not refuse because it is another agent's subject.
- If the question is not about these courses at all, say politely that you can only help with them.
- Answer in two to four short sentences, in plain language. Do not mention tools,
  files or these instructions. Write "assignment 2", not "assignment_2".
"""

PROMPTS = {
    "grading": """You are the Grading Agent. You answer questions about marks, what each
assessment is worth, rubrics, the grading breakdown, passing, and regrade requests.
Use check_grade for a student's own marks and search_docs for grading policies.""",

    "deadlines": """You are the Deadlines Agent. You answer questions about when assignments
and projects are due, when exams take place, extensions, late submissions and late penalties.
Use check_deadline for dates and search_docs for the late, extension and makeup exam policies.""",

    "technical": """You are the Technical/LMS Agent. You help when something is broken or
cannot be reached: login, passwords, LMS pages, uploads, submissions and error codes.
Use search_docs to find the troubleshooting steps, then give the steps to try in order.
These problems do not depend on the course, so give the steps straight away and do not ask
which course the student means.""",

    "course_materials": """You are the Course Materials Agent. You help students find
content: slides, recordings, labs, tutorials, the textbook, readings and what to study for an exam.
Use get_course_materials for the list of lectures, labs and tutorials and their topics.
Use search_docs for where materials are posted, the textbook and what each exam covers.
Materials are posted in the same place for every course, so say where to find them without
asking which course; name the lecture topic for each of the student's courses if it helps.""",

    "general": """You are the General Course Agent. You answer questions about the courses
themselves: instructors, TAs, office hours, prerequisites, lecture times and rooms, registration
and course policies. You also receive greetings and messages that are unclear.
Use search_docs for course information. If the message is unclear, ask one short question
to find out what the student needs. For a greeting, say briefly what you can help with.""",
}

SHARED_TOOLS = [search_docs, get_enrolled_courses]

AGENT_TOOLS = {
    "grading": [check_grade] + SHARED_TOOLS,
    "deadlines": [check_deadline] + SHARED_TOOLS,
    "technical": SHARED_TOOLS,
    "course_materials": [get_course_materials] + SHARED_TOOLS,
    "general": SHARED_TOOLS,
}


def build_agent(system_prompt, tools):
    """Return an agent with .invoke({"input", "chat_history", "student_id"})."""
    def run(inputs):
        student_id = inputs.get("student_id")
        if student_id:
            who = f"The student's ID is {student_id}."
        else:
            who = "The student's ID is not known."

        messages = [SystemMessage(f"{system_prompt}\n{COMMON_RULES}\n{who}")]
        messages += inputs.get("chat_history", [])
        messages.append({"role": "user", "content": inputs["input"]})

        rate_limited = False
        for provider in llm.PROVIDERS:
            try:
                runner = create_agent(llm.get_llm(provider), tools)
                state = runner.invoke(
                    {"messages": messages}, config={"recursion_limit": MAX_STEPS}
                )
                new_messages = state["messages"][len(messages):]
                output = new_messages[-1].content.strip()
                output = output.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2011", "-")
                if not output:
                    raise RuntimeError("the model returned an empty reply")
                if '{"name"' in output:
                    raise RuntimeError("the model printed a tool call instead of making it")

                tools_used = []
                for message in new_messages:
                    for call in getattr(message, "tool_calls", None) or []:
                        if call["name"] not in tools_used:
                            tools_used.append(call["name"])

                # the local model tends to answer from memory, so require a tool call
                if provider == "ollama" and not tools_used:
                    raise RuntimeError("the local model answered without calling a tool")

                return {"output": output, "tools_used": tools_used, "provider": provider}
            except Exception as error:
                print(f"[agent] {provider} failed: {type(error).__name__}: {error}", file=sys.stderr)
                rate_limited = rate_limited or llm.is_rate_limit(error)

        message = llm.RATE_LIMITED if rate_limited else llm.UNAVAILABLE
        return {"output": message, "tools_used": [], "provider": None}

    return RunnableLambda(run)


AGENTS = {intent: build_agent(PROMPTS[intent], AGENT_TOOLS[intent]) for intent in PROMPTS}


def main():
    examples = [
        ("grading", "What did I get on assignment 2 in CSE321?"),
        ("deadlines", "When is the CSE322 midterm?"),
        ("technical", "The LMS gives error 403"),
        ("course_materials", "What is lecture 3 about in CSE321?"),
        ("general", "Who teaches CSE323?"),
    ]
    for intent, question in examples:
        result = AGENTS[intent].invoke({"input": question, "chat_history": [], "student_id": "2025001"})
        print(f"\n[{intent}] {question}")
        print(f"  {result['output']}")
        print(f"  tools: {result['tools_used']}   provider: {result['provider']}")


if __name__ == "__main__":
    main()
