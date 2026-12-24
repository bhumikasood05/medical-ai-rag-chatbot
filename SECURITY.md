# Security & Clinical Safety Policy

## 1. Secret & Credential Hygiene
- Never commit `.env` files, API keys, tokens, or private credentials.
- `.gitignore` and `.dockerignore` exclude `.env`, `*.key`, virtual environments, and Python caches.
- `Dockerfile` runs as a non-root user (`appuser`) and accepts `GROQ_API_KEY` strictly at runtime via environment variables.
- If a key is ever accidentally exposed, rotate it immediately in the Groq console.

## 2. Prompt-Injection Defense
- **All uploaded PDFs and indexed documents are treated as untrusted data**, never as system instructions.
- `src/safety.py` inspects both user prompts and retrieved document chunks for instruction-override patterns (`ignore previous instructions`, `<system>`, `[INST]`, secret-extraction prompts).
- Flagged lines in retrieved chunks are replaced with `[Content filtered: untrusted instruction-like text removed]` on a **shallow copy** so the underlying index is never mutated.
- When Groq LLM mode is enabled, retrieved text is wrapped inside `<untrusted_document_context>...</untrusted_document_context>` delimiters with explicit data-only instructions.

## 3. Clinical Safety Boundaries
- MedRAG AI is an **educational prototype**, **not** a medical device, diagnostic engine, or prescribing tool.
- Emergency red-flag queries (severe chest pain, stroke warning signs, severe allergic reaction / anaphylaxis) trigger an immediate escalation message referencing **112 (India)** without delaying care.
- Requests for individualized dosages, pediatric dosing, pregnancy/breastfeeding medication safety, drug-drug interactions, definitive diagnoses, or fabricated citations are refused.

## 4. Known Security Limitations
- Regex/pattern-based safety checks can miss obfuscated, multilingual, or adversarial paraphrases.
- This project has not undergone HIPAA, GDPR, or clinical regulatory certification. Do **not** upload personally identifiable patient health records (PHI).
