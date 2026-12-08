import json
import re

from .evaluation import clamp_score, is_abstention
from .rag import build_context

GROUNDING_PROMPT = (
    "You check answers for hallucinations. "
    "You get a question, the passages a system was allowed to use, and the answer it gave. "
    "Go through the answer claim by claim and list every claim that the passages do not support, "
    "including numbers, names or details that were changed or invented. "
    "Simple arithmetic or reasoning based only on facts in the passages counts as supported. "
    "Then score faithfulness from 1 to 5, where 5 means everything is supported, "
    "3 means some details are unsupported, and 1 means it is mostly made up. "
    'Reply with JSON only, in this shape: {"faithfulness": 5, "unsupported_claims": [], "reason": "one short sentence"}'
)


def verdict_for(score):
    if score is None:
        return "unknown"
    if score >= 5:
        return "grounded"
    if score >= 3:
        return "partly_supported"
    return "unsupported"


def check_grounding(llm, question, answer, results):
    if is_abstention(answer):
        return {
            "verdict": "abstained",
            "faithfulness": None,
            "unsupported_claims": [],
            "reason": "The model said the documents do not answer this, so there is nothing to verify.",
        }
    if not results:
        return {
            "verdict": "unsupported",
            "faithfulness": 1,
            "unsupported_claims": [answer],
            "reason": "No passages were retrieved, so nothing in the answer can be supported.",
        }
    prompt = f"Question:\n{question}\n\nPassages:\n{build_context(results)}\n\nAnswer:\n{answer}"
    raw = llm.complete(GROUNDING_PROMPT, prompt, json_mode=True)
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0) if match else raw)
    except (json.JSONDecodeError, AttributeError):
        return {"verdict": "unknown", "faithfulness": None, "unsupported_claims": [], "reason": "The checker gave an unreadable reply."}
    score = clamp_score(data.get("faithfulness"))
    claims = [str(c) for c in data.get("unsupported_claims") or [] if str(c).strip()]
    return {
        "verdict": verdict_for(score),
        "faithfulness": score,
        "unsupported_claims": claims,
        "reason": str(data.get("reason", "")),
    }
