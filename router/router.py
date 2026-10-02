"""Route a message to an agent and run it."""

import re
import sys

from agents import llm
from agents.agents import AGENTS
from classifier.inference import classify

CONFIDENCE_THRESHOLD = 0.65
FALLBACK_INTENT = "general"

FOLLOW_UP_OPENERS = re.compile(
    r"^\W*(and|also|then|so|same|what about|how about|what if|is that|is it|it|that|this)\b",
    re.IGNORECASE,
)
SURE = 0.95  # a follow-up still switches agent above this confidence

MAX_HISTORY_MESSAGES = 6
MAX_MESSAGE_CHARS = 1000

TOO_LONG = (f"That message is too long for me to handle (the limit is {MAX_MESSAGE_CHARS} "
            "characters). Please shorten it to your main question.")


def apply_threshold(intent, confidence, threshold=CONFIDENCE_THRESHOLD, fallback=FALLBACK_INTENT):
    """Keep the predicted intent if the model is sure enough, else use the fallback."""
    if confidence < threshold:
        return fallback
    return intent


def is_follow_up(message):
    """True if the message opens with a continuation word such as "and" or "what about"."""
    return bool(FOLLOW_UP_OPENERS.search(message))


def choose_agent(message, intent, confidence, previous_agent=None, threshold=CONFIDENCE_THRESHOLD):
    """Decide which agent runs from the classifier's output."""
    if previous_agent not in AGENTS:
        return apply_threshold(intent, confidence, threshold)

    if is_follow_up(message) and confidence < SURE:
        return previous_agent

    return apply_threshold(intent, confidence, threshold, fallback=previous_agent)


def select_intent(message, previous_agent=None):
    """Return (predicted_intent, confidence, selected_intent) for one message."""
    try:
        intent, confidence = classify(message)
    except Exception as error:
        print(f"[router] classifier failed: {type(error).__name__}: {error}", file=sys.stderr)
        return FALLBACK_INTENT, 0.0, FALLBACK_INTENT

    return intent, confidence, choose_agent(message, intent, confidence, previous_agent)


def recent_turns(chat_history, limit=MAX_HISTORY_MESSAGES):
    """Keep only the newest messages, and only their role and text."""
    return [{"role": turn["role"], "content": turn["content"]} for turn in chat_history[-limit:]]


def route_and_run(message, chat_history, student_id=None, previous_agent=None):
    """Send one message to the agent the classifier selects and return its reply."""
    intent, confidence, selected_intent = select_intent(message, previous_agent=previous_agent)

    if len(message) > MAX_MESSAGE_CHARS:
        result = {"output": TOO_LONG, "tools_used": [], "provider": None}
    else:
        try:
            result = AGENTS[selected_intent].invoke({
                "input": message,
                "chat_history": recent_turns(chat_history),
                "student_id": student_id,
            })
        except Exception as error:
            print(f"[router] {selected_intent} agent failed: {type(error).__name__}: {error}",
                  file=sys.stderr)
            result = {"output": llm.UNAVAILABLE, "tools_used": [], "provider": None}

    return {
        "reply": result["output"],
        "predicted_intent": intent,
        "confidence": confidence,
        "selected_agent": selected_intent,
        "tools_used": result["tools_used"],
        "provider": result["provider"],
    }


def main():
    messages = sys.argv[1:] or [
        "When is the CSE321 project due?",
        "What about Assignment 2?",
    ]
    history = []
    previous_agent = None
    for message in messages:
        result = route_and_run(message, history, student_id="2025001", previous_agent=previous_agent)
        note = "" if result["selected_agent"] == result["predicted_intent"] else "  (low confidence)"
        print(f"\n{message!r}")
        print(f"  predicted {result['predicted_intent']}, {result['confidence']:.2f}"
              f" -> agent: {result['selected_agent']}{note}")
        print(f"  tools: {result['tools_used']}   provider: {result['provider']}")
        print(f"  {result['reply']}")

        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": result["reply"]})
        previous_agent = result["selected_agent"]


if __name__ == "__main__":
    main()
