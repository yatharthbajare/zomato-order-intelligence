"""Language-model backend for Part D: a local Hugging Face model when available, otherwise a deterministic stub.

Backend selection (environment variable SUPPORT_LLM):
  * "qwen" (default)   -> Qwen/Qwen2.5-0.5B-Instruct through `transformers` on CPU, greedy decoding (do_sample=False).
                         Falls back to the stub (and says so) if the model cannot be downloaded or loaded.
  * "stub"             -> deterministic stub, no download, identical results on every machine.

The stub follows the brief's free path: keyword rules for triage (built from the label descriptions and
worked examples it finds in the prompt), the top retrieved policy text returned verbatim for answers, and an
overlap-based scorer for the judge.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"
STOPWORDS = set("""a an the i my me we our you your is are was were be been to of for in on at by and or but not no it
this that with from as do does did have has had can could will would please help urgent very since long still yet
order orders get got any about what how when which who why one two time third yesterday placed disappointed""".split())


def tokens(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if t in STOPWORDS or len(t) < 2:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(t) > 4 and t.endswith(suf):
                t = t[: -len(suf)]
                break
        out.append(t)
    return out


# ------------------------------------------------------------------ stub "model"
def _stub_triage(prompt: str) -> str:
    """Score the ticket against a lexicon read from the prompt (label descriptions + worked examples)."""
    lexicon: dict[str, dict[str, float]] = {lab: {} for lab in LABELS}
    for lab, desc in re.findall(r"^- (\w+): (.+)$", prompt, flags=re.M):
        if lab in lexicon:
            for t in tokens(lab.replace("_", " ") + " " + desc):
                lexicon[lab][t] = lexicon[lab].get(t, 0) + 1.0
    for ex_text, ex_lab in re.findall(r'^Ticket: (.+)\nOutput: \{"category": "(\w+)"\}', prompt, flags=re.M):
        if ex_lab in lexicon:
            for t in tokens(ex_text):
                lexicon[ex_lab][t] = lexicon[ex_lab].get(t, 0) + 2.0      # a worked example is stronger evidence
    ticket = re.findall(r"^Ticket: (.+)\nOutput:\s*$", prompt, flags=re.M)[-1]
    toks = tokens(ticket)
    scores = {lab: sum(lex.get(t, 0.0) for t in toks) for lab, lex in lexicon.items()}
    best = max(scores.values())
    winners = [lab for lab, s in scores.items() if s == best]
    if best == 0:
        return "I am not sure which category this ticket belongs to."          # unparsable -> counted invalid
    if len(winners) > 1:
        return json.dumps({"category": "/".join(winners)})                     # ambiguous -> invalid label
    return json.dumps({"category": winners[0]})


def _stub_answer(prompt: str) -> str:
    """Return the top retrieved policy (first context line) verbatim, or 'I do not know' if there is no context."""
    m = re.search(r"CONTEXT:\n(.+?)\n", prompt)
    if not m or not m.group(1).strip():
        return "I do not know."
    return m.group(1).strip()


@lru_cache(maxsize=1)
def _load_qwen():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN_ID)
    model = AutoModelForCausalLM.from_pretrained(QWEN_ID)
    model.eval()
    return tok, model


@lru_cache(maxsize=1)
def backend_name() -> str:
    want = os.environ.get("SUPPORT_LLM", "qwen").lower()
    if want == "qwen":
        try:
            _load_qwen()
            return QWEN_ID
        except Exception as exc:  # no network / not enough memory -> documented fallback
            print(f"[llm] could not load {QWEN_ID} ({type(exc).__name__}); using the deterministic stub")
    return "deterministic-stub"


def generate(prompt: str, task: str, max_new_tokens: int = 96) -> str:
    """task is 'triage', 'answer' or 'judge' (the stub needs to know which rule to apply)."""
    if backend_name() != "deterministic-stub":
        import torch
        tok, model = _load_qwen()
        msgs = [{"role": "user", "content": prompt}]
        inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    if task == "triage":
        return _stub_triage(prompt)
    if task == "answer":
        return _stub_answer(prompt)
    raise ValueError("the stub judge is called through app.assistant.judge_answer")
