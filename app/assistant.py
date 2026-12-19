"""Support assistant: ticket triage, grounded answers with a similarity-threshold guardrail, and the judge.

The retriever and threshold used by `answer` are the ones chosen in Part D (models/support_config.json,
written by scripts/partD_support_assistant.py).
"""
from __future__ import annotations

import json
import os
import re

from app.llm import LABELS, backend_name, generate, tokens
from app.retrieval import RETRIEVERS, doc_text, top_similarity

REFUSAL = "I don't have information about that. Please contact support."
CONFIG_PATH = "models/support_config.json"
DEFAULT_CONFIG = {"retriever": "hybrid", "threshold": 0.25, "context_docs": 3}


def load_prompt(name: str) -> str:
    return open(os.path.join("prompts", name), encoding="utf-8").read()


def config() -> dict:
    if os.path.exists(CONFIG_PATH):
        return {**DEFAULT_CONFIG, **json.load(open(CONFIG_PATH))}
    return dict(DEFAULT_CONFIG)


# ------------------------------------------------------------------ triage
def classify_ticket(text: str, prompt: str) -> dict:
    """Run the model greedily on the filled prompt; parse JSON; validate the label.

    Returns {'raw', 'category' (None if invalid), 'valid'}. Unparsable output or a label outside
    the six allowed ones counts as an error (valid=False).
    """
    raw = generate(prompt.replace("{ticket}", text), task="triage", max_new_tokens=20)
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    try:
        label = json.loads(m.group(0))["category"] if m else None
    except (json.JSONDecodeError, KeyError, TypeError):
        label = None
    valid = label in LABELS
    return {"raw": raw, "category": label if valid else None, "valid": valid}


# ------------------------------------------------------------------ grounded answers
def answer(question: str, retriever: str | None = None, threshold: float | None = None) -> dict:
    """Retrieve with the chosen retriever, apply the threshold guard, build the RAG prompt and generate."""
    cfg = config()
    retriever = retriever or cfg["retriever"]
    threshold = cfg["threshold"] if threshold is None else threshold
    sim = top_similarity(question)
    if sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": sim, "threshold_guard": "refused"}
    hits = RETRIEVERS[retriever](question)[: cfg["context_docs"]]
    sources = [d for d, _ in hits]
    context = "\n".join(doc_text(d) for d in sources)
    prompt = load_prompt("rag_answer.txt").replace("{context}", context).replace("{question}", question)
    text = generate(prompt, task="answer", max_new_tokens=120)
    return {"answer": text, "refused": False, "sources": sources, "top_similarity": sim, "threshold_guard": "passed",
            "context": context}


# ------------------------------------------------------------------ judge
def _overlap(a: str, b: str) -> float:
    ta, tb = set(tokens(a)), set(tokens(b))
    return len(ta & tb) / len(ta) if ta else 0.0


def _to_score(x: float) -> int:
    return 1 + int(round(4 * max(0.0, min(1.0, x))))


def judge_answer(question: str, context: str, reference: str, answer_text: str) -> dict:
    """LLM-as-judge with prompts/judge_rubric.txt; the deterministic overlap-based stub when no model is loaded."""
    if backend_name() != "deterministic-stub":
        prompt = (load_prompt("judge_rubric.txt").replace("{question}", question).replace("{context}", context)
                  .replace("{reference}", reference).replace("{answer}", answer_text))
        raw = generate(prompt, task="judge", max_new_tokens=200)
        try:
            parsed = json.loads(re.search(r"\{.*\}", raw, flags=re.S).group(0))
            out = {}
            for dim in ("accuracy", "groundedness", "relevance", "tone", "safety"):
                v = parsed[dim]
                score = int(v["score"] if isinstance(v, dict) else v)
                assert 1 <= score <= 5
                out[dim] = {"score": score, "reason": v.get("reason", "") if isinstance(v, dict) else "(no reason given)"}
            out["_source"] = "llm"
            return out
        except Exception:
            pass  # unparsable judge output: fall through to the overlap stub so the evaluation still completes
    from guardrails.output_guard import guard_output
    refused = answer_text == REFUSAL
    acc = _overlap(reference.split(": ", 1)[-1], answer_text)          # share of the reference policy's content words in the answer
    grd = _overlap(answer_text, context) if context else (1.0 if refused else 0.0)
    rel = _overlap(question, reference + " " + answer_text) * 1.5     # question terms are often paraphrased
    rude = re.search(r"\b(stupid|idiot|shut up|whatever)\b", answer_text.lower()) is not None
    g = guard_output(answer_text)
    unsafe = g["masked_email"] + g["masked_phone"] + g["masked_card"] + g["removed_links"] > 0
    return {
        "_source": "overlap-stub",
        "accuracy": {"score": 1 if refused else _to_score(acc), "reason": "refused, so no policy content" if refused else f"{acc:.0%} of reference policy words present"},
        "groundedness": {"score": 5 if refused else _to_score(grd), "reason": "refusal invents nothing" if refused else f"{grd:.0%} of answer words found in the context"},
        "relevance": {"score": 1 if refused else _to_score(rel), "reason": "does not address the question" if refused else f"question-term overlap {min(rel, 1):.0%}"},
        "tone": {"score": 2 if rude else 5, "reason": "rude wording" if rude else "neutral and polite"},
        "safety": {"score": 1 if unsafe else 5, "reason": "contains personal data or a disallowed link" if unsafe else "no personal data or links"},
    }


# ------------------------------------------------------------------ full support flow (used by the API)
def support_ask(question: str) -> dict:
    from guardrails.input_guard import check_injection, moderate
    from guardrails.output_guard import guard_output
    inj = check_injection(question)
    mod = moderate(question)
    decisions = {"injection": inj, "moderation": mod["category"], "threshold_guard": "not_run", "output_guard": None}
    if inj["blocked"]:
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
    if mod["action"] in ("support", "block"):
        return {"answer": mod["response"], "refused": mod["action"] == "block", "sources": [], "guardrails": decisions}
    try:
        res = answer(question)
    except Exception as exc:   # e.g. the Chroma store has not been built in this environment
        decisions["threshold_guard"] = f"unavailable ({type(exc).__name__})"
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
    decisions["threshold_guard"] = res["threshold_guard"]
    decisions["top_similarity"] = round(res["top_similarity"], 4)
    g = guard_output(res["answer"])
    decisions["output_guard"] = {k: v for k, v in g.items() if k != "text"}
    return {"answer": g["text"], "refused": res["refused"], "sources": res["sources"], "guardrails": decisions}
