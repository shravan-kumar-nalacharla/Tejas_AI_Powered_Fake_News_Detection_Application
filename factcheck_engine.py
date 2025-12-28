# factcheck_engine.py
"""
Production-grade semantic fact-checking engine.
Operator-driven reasoning, not rule explosion.
Safe to replace existing engine without touching app.py.
"""

import re
import time
import json
import hashlib
from typing import List, Dict, Any, Tuple, Optional
from urllib.parse import urlparse
from threading import Lock

import requests
from ddgs import DDGS
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util


# =====================
# GLOBALS & MODELS
# =====================
CLASSIFIER_MODEL = "shravan1nala/tejas-fake-news-model-v3"
EMBEDDER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "roberta-large-mnli"

MAX_EVIDENCE = 40
TOP_K = 10
THRESH_EVIDENCE = 0.6
THRESH_SUPPORT_DOMAINS = 2

USER_AGENT = "TejasFactChecker/1.0"

print("Loading models...")
classifier = pipeline("text-classification", model=CLASSIFIER_MODEL)
embedder = SentenceTransformer(EMBEDDER_MODEL)
nli = pipeline("text-classification", model=NLI_MODEL)
print("Models loaded.")

_CACHE: Dict[str, Any] = {}
_LOCK = Lock()


# =====================
# UTILS
# =====================
def cache_get(k: str) -> Any:
    with _LOCK:
        return _CACHE.get(k)


def cache_set(k: str, v: Any) -> None:
    with _LOCK:
        _CACHE[k] = v


def sha(x: str) -> str:
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def authority(url: str) -> float:
    d = domain(url)
    if d.endswith(".gov") or d.endswith(".edu") or "wikipedia.org" in d:
        return 1.0
    if any(x in d for x in ["reuters", "bbc", "thehindu", "guardian", "ndtv"]):
        return 0.8
    return 0.3


# =====================
# SEMANTIC OPERATOR EXTRACTION
# =====================
def extract_operator(claim: str) -> str:
    c = claim.lower()
    if any(x in c for x in ["first", "only", "sole"]):
        return "EXCLUSIVITY"
    if any(x in c for x in ["member of", "belongs to", "part of"]):
        return "SET_MEMBERSHIP"
    if any(x in c for x in ["happening", "will be held", "event", "festival"]):
        return "EVENT"
    if re.search(r"\b(19\d{2}|20\d{2})\b", c):
        return "TEMPORAL"
    return "GENERAL"


# =====================
# EVIDENCE RETRIEVAL
# =====================
def retrieve_evidence(claim: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    seen: set[str] = set()
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(claim, max_results=MAX_EVIDENCE):
                url = r.get("href")
                if not url:
                    continue
                d = domain(url)
                if d in seen:
                    continue
                seen.add(d)
                results.append(
                    {
                        "url": url,
                        "domain": d,
                        "snippet": r.get("body", "") or "",
                        "title": r.get("title", "") or "",
                    }
                )
    except Exception as e:
        # non-fatal: return whatever we have or empty list
        print(f"[DDGS ERROR] {e}")
    return results


# =====================
# EVIDENCE SCORING
# =====================
def score_evidence(claim: str, evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    snippets = [e["snippet"] for e in evidence]
    if not snippets:
        return []

    try:
        claim_emb = embedder.encode(claim, convert_to_tensor=True)
        emb = embedder.encode(snippets, convert_to_tensor=True)
        sims = util.cos_sim(claim_emb, emb)[0]
    except Exception as e:
        # fallback: no embeddings -> return original evidence with low scores
        print(f"[EMBED ERROR] {e}")
        for e in evidence:
            e["score"] = 0.0
        return evidence

    scored = []
    # sims is a tensor; iterate and convert
    for e, s in zip(evidence, sims):
        # convert tensor scalar to python float
        try:
            s_val = float(s.item())  # in [-1,1]
        except Exception:
            s_val = 0.0
        sim = (s_val + 1.0) / 2.0  # normalize to [0,1]
        auth = float(authority(e["url"]))
        score = float(0.6 * sim + 0.4 * auth)
        # place only JSON-serializable fields
        scored.append(
            {
                "url": e["url"],
                "domain": e["domain"],
                "title": e.get("title", ""),
                "snippet": e.get("snippet", ""),
                "sim": float(sim),
                "authority": auth,
                "score": score,
            }
        )
    return sorted(scored, key=lambda x: x["score"], reverse=True)


# =====================
# CONTRADICTION CHECK
# =====================
def has_contradiction(claim: str, evidence: List[Dict[str, Any]]) -> Tuple[bool, Optional[Dict[str, Any]]]:
    for e in evidence:
        snippet = e.get("snippet", "")
        if not snippet:
            continue
        key = sha(snippet + "||" + claim)
        cached = cache_get(key)
        if cached is not None:
            # cached is label string
            lab = str(cached).upper()
            if "CONTRA" in lab:
                return True, e
            else:
                continue

        # Run NLI safely
        txt = snippet + " </s></s> " + claim
        try:
            out = nli(txt, truncation=True)
            if isinstance(out, list) and len(out) > 0:
                top = out[0]
            else:
                top = out
            label = str(top.get("label", "")).upper()
            cache_set(key, label)
            if "CONTRA" in label:  # handles 'CONTRADICTION' or similar
                return True, e
        except Exception as ex:
            # don't fail whole pipeline for one NLI error
            print(f"[NLI ERROR] {ex}")
            cache_set(key, "ERROR")
            continue
    return False, None


# =====================
# DECISION ENGINE
# =====================
def decide(claim: str, operator: str, scored: List[Dict[str, Any]]) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    if not scored:
        return "INSUFFICIENT", ["No evidence found"], []

    # 1) Contradiction check (highest priority)
    contradiction, contra_ev = has_contradiction(claim, scored[:TOP_K])
    if contradiction:
        return "FALSE", ["Authoritative contradiction detected"], [contra_ev]

    # 2) Cross-domain corroboration
    supporting = [e for e in scored if float(e.get("score", 0.0)) >= THRESH_EVIDENCE]
    domains = {e["domain"] for e in supporting}
    if len(domains) >= THRESH_SUPPORT_DOMAINS:
        return "TRUE", ["Cross-domain corroboration"], supporting[:5]

    # 3) Operator-specific fallbacks (simple for now)
    if operator == "SET_MEMBERSHIP":
        # conservative: require explicit snippet match
        for e in scored[:TOP_K]:
            s = e.get("snippet", "").lower()
            if "is a member of" in s or "belongs to" in s or "member of the" in s:
                return "TRUE", ["Explicit membership found in snippet"], [e]
        return "INSUFFICIENT", ["No explicit membership confirmation found"], []

    if operator == "EXCLUSIVITY":
        # check top snippet text for exclusivity words and authority
        for e in scored[:TOP_K]:
            if e.get("score", 0.0) >= THRESH_EVIDENCE and any(x in e.get("snippet", "").lower() for x in ["first", "only", "first country", "first nation"]):
                return "TRUE", ["Exclusive recognition corroborated"], [e]
        return "INSUFFICIENT", ["No strong exclusive corroboration"], []

    # default fallback
    return "INSUFFICIENT", ["Insufficient corroboration"], []


# =====================
# PUBLIC API
# =====================
def fact_check(text: str) -> Dict[str, Any]:
    start = time.time()
    claim = (text or "").strip()
    # keep first sentence as claim candidate
    if "." in claim:
        claim = claim.split(".", 1)[0].strip()

    operator = extract_operator(claim)
    evidence = retrieve_evidence(claim)
    scored = score_evidence(claim, evidence)

    verdict, reasons, supporting = decide(claim, operator, scored)

    # normalize classifier output to match FastAPI schema (label + confidence)
    raw_model = None
    try:
        out = classifier(text)
        if isinstance(out, list) and out:
            raw_model = out[0]
        elif isinstance(out, dict):
            raw_model = out
    except Exception as e:
        print(f"[CLASSIFIER ERROR] {e}")

    if raw_model is None:
        model_signal = {"label": None, "confidence": 0.0}
    else:
        lbl = raw_model.get("label")
        sc = float(raw_model.get("score", 0.0))
        model_signal = {"label": lbl, "confidence": round(sc, 3)}

    return {
        "claim": claim,
        "verdict": verdict,
        "model_signal": model_signal,
        "reasons": reasons,
        "top_sources": [e["url"] for e in scored[:5]],
        "supporting": supporting,
        "meta": {
            "operator": operator,
            "evidence_count": len(scored),
            "time_taken_s": round(time.time() - start, 2),
        },
    }
