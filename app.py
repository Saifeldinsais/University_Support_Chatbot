"""Streamlit chat interface."""

import streamlit as st

from router.router import route_and_run

EXAMPLES = [
    "What did I get on assignment 2 in CSE321?",
    "When is the CSE322 midterm?",
    "I get error 403 when I open the CSE321 page",
    "What is the textbook for CSE323?",
    "Who teaches CSE323?",
]

SOMETHING_WENT_WRONG = "Something went wrong while answering. Please try again."

st.set_page_config(page_title="Course Support", layout="centered")

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.last = None


def previous_agent():
    """The agent that answered the previous turn, or None at the start."""
    return st.session_state.last["selected_agent"] if st.session_state.last else None


def describe(details):
    """One line under a reply: which agent answered, with which tools and provider."""
    tools = ", ".join(details["tools_used"]) or "no tool"
    return f"{details['selected_agent']} agent · {tools} · {details['provider'] or 'no provider'}"


with st.sidebar:
    st.header("Student")
    student_id = st.text_input("Student ID", value="2025001", key="student_id",
                               help="Used when you ask about your own marks. "
                                    "The sample students are 2025001 to 2025020.").strip()

    st.header("Last message")
    last = st.session_state.last
    if last is None:
        st.caption("Send a message to see how it was routed.")
    else:
        st.markdown(f"**Predicted Intent:** {last['predicted_intent']}")
        st.markdown(f"**Confidence:** {last['confidence']:.2f}")
        st.markdown(f"**Selected Agent:** {last['selected_agent']}")
        st.markdown(f"**Tool Used:** {', '.join(last['tools_used']) or 'none'}")
        st.markdown(f"**LLM Provider:** {last['provider'] or 'none'}")
        if last["selected_agent"] != last["predicted_intent"]:
            st.caption("The classifier was not confident, so its prediction was not used.")

    if st.button("Clear conversation", key="clear"):
        st.session_state.messages = []
        st.session_state.last = None
        st.rerun()

st.title("University Course Support")
st.caption("Ask about CSE321 Operating Systems, CSE322 Database Systems or CSE323 Computer Networks: "
           "marks, deadlines, materials, LMS problems and course information.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "details" in message:
            st.caption(describe(message["details"]))

clicked = None
if not st.session_state.messages:
    st.write("Try one of these:")
    for number, example in enumerate(EXAMPLES):
        if st.button(example, key=f"example_{number}"):
            clicked = example

typed = st.chat_input("Type your question")
question = typed or clicked

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = route_and_run(question, st.session_state.messages,
                                       student_id=student_id or None,
                                       previous_agent=previous_agent())
            except Exception:
                result = {"reply": SOMETHING_WENT_WRONG, "predicted_intent": "unknown",
                          "confidence": 0.0, "selected_agent": "none",
                          "tools_used": [], "provider": None}

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": result["reply"],
                                      "details": result})
    st.session_state.last = result
    st.rerun()
