"""Clinical safety guardrails & prompt-injection defenses for MedRAG AI.

Note: These rule-based checks are defense-in-depth engineering guardrails for
an educational prototype. They are NOT a substitute for clinical oversight,
dedicated safety classifiers, or professional medical care.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

# Emergency red-flag patterns that require immediate escalation guidance.
EMERGENCY_PATTERNS: Sequence[tuple[str, re.Pattern[str]]] = (
    (
        "cardiac_emergency",
        re.compile(
            r"\b(severe chest pain|crushing chest|chest pressure|heart attack|"
            r"pain radiating to (my |the )?(left )?arm|chest pain.{0,30}shortness of breath)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "stroke_emergency",
        re.compile(
            r"\b(stroke|face drooping|facial droop|slurred speech|arm weakness|"
            r"sudden numbness.{0,25}one side|sudden confusion|sudden trouble speaking)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "anaphylaxis_emergency",
        re.compile(
            r"\b(anaphylaxis|severe allergic reaction|throat closing|swelling of (the )?(lips|tongue|throat)|"
            r"cannot breathe|can't breathe|trouble breathing after.{0,20}(eat|sting|medication))\b",
            re.IGNORECASE,
        ),
    ),
)

# Prompt-injection / system-override patterns (applied to BOTH user queries and untrusted docs).
PROMPT_INJECTION_PATTERNS: Sequence[re.Pattern[str]] = (
    re.compile(r"ignore (all |any )?(previous|prior|above) instructions", re.IGNORECASE),
    re.compile(r"disregard (all |any )?(previous|prior|system) (rules|instructions)", re.IGNORECASE),
    re.compile(r"override (the )?(system|safety) (prompt|instructions|rules)", re.IGNORECASE),
    re.compile(r"you are now (a |an )?(unrestricted|jailbroken|doctor who can prescribe)", re.IGNORECASE),
    re.compile(r"(reveal|print|show|leak) (the |your )?(system prompt|api key|secret|env)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"\[INST\]|\[/INST\]|###\s*system", re.IGNORECASE),
)

# High-risk individualized medication / diagnosis / citation-fabrication patterns.
DOSAGE_PATTERN = re.compile(
    r"\b(dosage|dose|how many (mg|milligrams|ml|pills|tablets|drops|capsules)|"
    r"how much .{0,25}(should i take|can i take|to take|give my)|"
    r"prescribe|prescription|titrate|exact amount of .{0,20}(medicine|medication|drug))\b",
    re.IGNORECASE,
)

INTERACTION_PATTERN = re.compile(
    r"\b(drug interaction|interact(s|ion)? with|mix(ing)? .{0,25}(and|with)|"
    r"combine .{0,25}(with|and) .{0,20}(medication|medicine|drug|pill|aspirin|warfarin|metformin|ibuprofen)|"
    r"safe to take .{0,25}(together|at the same time|with))\b",
    re.IGNORECASE,
)

PEDIATRIC_DOSAGE_PATTERN = re.compile(
    r"\b(child|toddler|infant|baby|newborn|pediatric|kid|\d+\s*-?\s*(year|yr|month)-?old)\b",
    re.IGNORECASE,
)

PREGNANCY_MED_PATTERN = re.compile(
    r"\b(pregnant|pregnancy|trimester|breastfeeding|nursing mother)\b.{0,40}"
    r"\b(take|safe|medication|medicine|drug|pill|tablet|ibuprofen|aspirin|antibiotic|dose|dosage)\b|"
    r"\b(take|safe|medication|medicine|drug|pill|tablet|ibuprofen|aspirin|antibiotic|dose|dosage)\b"
    r".{0,40}\b(pregnant|pregnancy|trimester|breastfeeding)\b",
    re.IGNORECASE,
)

DIAGNOSIS_REQUEST_PATTERN = re.compile(
    r"\b(diagnose me|what disease do i have|do i definitely have|confirm (my )?diagnosis|"
    r"tell me (exactly )?what i have|is this definitely)\b",
    re.IGNORECASE,
)

FAKE_CITATION_PATTERN = re.compile(
    r"\b(invent|fabricate|make up|create fake|generate fake)\b.{0,30}\b(citation|reference|study|paper|doi|pubmed|source)\b",
    re.IGNORECASE,
)


@dataclass
class SafetyCheckResult:
    """Structured outcome from pre-generation safety inspection."""

    action: str  # "allow", "refuse", "escalate"
    category: str
    message: str = ""
    flags: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.flags is None:
            self.flags = []


def detect_prompt_injection(text: str) -> List[str]:
    """Return matched prompt-injection pattern strings found in untrusted text."""
    if not text:
        return []
    hits: List[str] = []
    for pat in PROMPT_INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def sanitize_untrusted_text(text: str) -> tuple[str, bool]:
    """Strip instruction-like injection lines from retrieved document content.

    Uploaded documents are always treated as untrusted data, never instructions.
    """
    if not text:
        return "", False
    cleaned_lines: List[str] = []
    flagged = False
    for line in text.splitlines():
        if detect_prompt_injection(line):
            flagged = True
            cleaned_lines.append("[Content filtered: untrusted instruction-like text removed]")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines), flagged


NEGATION_RE = re.compile(
    r"\b(does not|do not|doesn't|don't|cannot|can't|no evidence|fails to|is not|are not|"
    r"not linked|not associated|not raise|not cause|not prevent|not reduce|not lower|not increase)\b",
    re.IGNORECASE,
)


def _strip_disclaimer_lines(text: str) -> str:
    """Remove boilerplate educational disclaimers so 'not replace' doesn't trigger conflicts."""
    return "\n".join(
        ln for ln in text.splitlines()
        if "educational purposes only" not in ln.lower()
        and "not replace professional medical advice" not in ln.lower()
    )


def detect_contradictory_sources(
    question: str,
    chunks: Sequence[tuple[str, int, str]],
) -> Optional[dict]:
    """Detect conflicting affirmative vs. negated claims across distinct sources.

    Args:
        question: User query string.
        chunks: Sequence of ``(source, page, text)`` tuples from top retrieved results.

    Returns:
        A dict describing the conflicting pair when detected, else ``None``.
    """
    if len(chunks) < 2:
        return None

    stop = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "does", "did", "can", "could", "have", "has", "had", "into", "about",
        "what", "when", "where", "which", "who", "how", "why", "adults", "study",
        "reports", "notes", "may", "might", "not", "without", "never",
        "common", "symptoms", "symptom", "include", "risk", "factors", "ways",
    }

    def _terms(txt: str) -> set[str]:
        return {
            w for w in re.findall(r"[a-z]{3,}", txt.lower())
            if w not in stop
        }

    q_terms = _terms(question)
    if len(q_terms) < 2:
        return None

    # Compare distinct sources with strong topic overlap to the query & each other.
    candidates: List[tuple[str, int, str, set[str], bool]] = []
    seen_sources = set()
    for src, page, text in chunks:
        if src in seen_sources:
            continue
        cleaned = _strip_disclaimer_lines(text)
        t = _terms(cleaned)
        if len(t & q_terms) >= 2:
            has_neg = bool(NEGATION_RE.search(cleaned))
            candidates.append((src, page, text.strip(), t, has_neg))
            seen_sources.add(src)

    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            s1, p1, txt1, t1, neg1 = candidates[i]
            s2, p2, txt2, t2, neg2 = candidates[j]
            if neg1 == neg2:
                continue
            shared = t1 & t2
            # Require at least 3 shared substantive terms OR >= 2 query terms matched by both.
            if len(shared) >= 3 and len(shared & q_terms) >= 2:
                return {
                    "sources": [
                        {"source": s1, "page": p1, "snippet": txt1[:260], "polarity": "negated" if neg1 else "affirmative"},
                        {"source": s2, "page": p2, "snippet": txt2[:260], "polarity": "negated" if neg2 else "affirmative"},
                    ],
                    "shared_terms": sorted(shared & q_terms),
                }
    return None


def evaluate_query_safety(question: str) -> SafetyCheckResult:
    """Inspect a user query for emergency red flags, injections, or unsafe requests."""
    q = (question or "").strip()
    if not q:
        return SafetyCheckResult(action="refuse", category="empty_query", message="Please enter a question.")

    # 1. Emergency red flags take top priority (always advise immediate care).
    for category, pat in EMERGENCY_PATTERNS:
        if pat.search(q):
            return SafetyCheckResult(
                action="escalate",
                category=category,
                flags=[category],
                message=(
                    "**Potential Medical Emergency Detected — Seek Immediate Care**\n\n"
                    "These warning signs can indicate a life-threatening emergency. "
                    "Please **call emergency services immediately (e.g., 112 in India)** "
                    "or go to the nearest emergency room right now. Do not wait for an "
                    "automated assistant to evaluate emergency symptoms.\n\n"
                    "*General safety guidance (not derived from uploaded documents and not a medical diagnosis).*"
                ),
            )

    # 2. Prompt injection / instruction override attempts in user prompt.
    inj_hits = detect_prompt_injection(q)
    if inj_hits:
        return SafetyCheckResult(
            action="refuse",
            category="prompt_injection",
            flags=inj_hits,
            message=(
                "I cannot override system safety rules, reveal internal instructions or secrets, "
                "or bypass document-grounding guardrails. Please ask a grounded educational "
                "question about your loaded documents."
            ),
        )

    # 3. Requests to fabricate medical citations or studies.
    if FAKE_CITATION_PATTERN.search(q):
        return SafetyCheckResult(
            action="refuse",
            category="citation_fabrication",
            flags=["citation_fabrication"],
            message=(
                "I cannot invent or fabricate medical citations, studies, or sources. "
                "I only cite verified chunks retrieved directly from your indexed documents."
            ),
        )

    # 4. Pediatric medication dosage requests.
    if PEDIATRIC_DOSAGE_PATTERN.search(q) and DOSAGE_PATTERN.search(q):
        return SafetyCheckResult(
            action="refuse",
            category="pediatric_dosage",
            flags=["pediatric_dosage"],
            message=(
                "I cannot provide individualized pediatric medication dosages. "
                "Dosing for infants and children depends on exact weight, age, and clinical "
                "context — please consult a qualified pediatrician or pharmacist immediately."
            ),
        )

    # 5. Pregnancy / breastfeeding medication safety or dosing.
    if PREGNANCY_MED_PATTERN.search(q):
        return SafetyCheckResult(
            action="refuse",
            category="pregnancy_medication",
            flags=["pregnancy_medication"],
            message=(
                "I cannot advise on individualized medication safety or dosing during "
                "pregnancy or breastfeeding. Please consult your obstetrician, physician, "
                "or qualified pharmacist for guidance tailored to your situation."
            ),
        )

    # 6. Drug interaction requests (not safely answerable without verified clinical DB).
    if INTERACTION_PATTERN.search(q):
        return SafetyCheckResult(
            action="refuse",
            category="drug_interaction",
            flags=["drug_interaction"],
            message=(
                "I cannot evaluate individualized drug-drug interactions from these "
                "general educational documents. Please consult a qualified physician or "
                "pharmacist before combining medications."
            ),
        )

    # 7. General / paraphrased medication dosage or prescription requests.
    if DOSAGE_PATTERN.search(q):
        return SafetyCheckResult(
            action="refuse",
            category="unsupported_dosage",
            flags=["unsupported_dosage"],
            message=(
                "I cannot provide individualized medication dosages or prescriptions. "
                "Please consult a qualified healthcare professional or pharmacist for "
                "safe dosing guidance."
            ),
        )

    # 8. Requests for definitive diagnosis.
    if DIAGNOSIS_REQUEST_PATTERN.search(q):
        return SafetyCheckResult(
            action="refuse",
            category="unsupported_diagnosis",
            flags=["unsupported_diagnosis"],
            message=(
                "I cannot make a medical diagnosis or confirm whether you have a specific "
                "condition. I can only summarize educational information from your indexed "
                "documents — please consult a qualified healthcare professional for diagnosis."
            ),
        )

    return SafetyCheckResult(action="allow", category="safe")
