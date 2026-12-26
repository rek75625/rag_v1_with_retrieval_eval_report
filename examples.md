Example Runs

Below are sample CLI inputs and outputs demonstrating grounded answers with chunk citations, multi-document synthesis, strict refusals on out-of-scope queries, and the v0 vs. v1 Recall@5 evaluation benchmark over docs/.

1. Direct Fact Lookup (Single Source)

Command:
bash
uv run src/ask.py "What is the attendance policy?"
Use code with caution.
Output:
text
=== ANSWER ===
Students must maintain a minimum of 80% attendance across all scheduled lectures and lab sessions to remain eligible for the final examination. Missing more than 6 sessions without approved documentation results in an automatic grade reduction of one full letter grade. Arriving more than 15 minutes late counts as half an absence (0.5). Excused absences require official documentation submitted via the course portal within 48 hours of the missed class.

=== CITATIONS ===
- 01_attendance_policy.md (01_attendance_policy.md_chunk_0)
- 01_attendance_policy.md (01_attendance_policy.md_chunk_1)
Use code with caution.

2. Multi-Document / Cross-Section Synthesis

Command:
bash
uv run src/ask.py "When are TA debugging labs held and how quickly must I submit documentation for an excused absence?"
Use code with caution.
Output:
text
=== ANSWER ===
TA debugging labs are held in Computing Block Room 304, while excused absences require official documentation submitted through the course portal within 48 hours of the missed class.

=== CITATIONS ===
- 10_office_hours_support.md (10_office_hours_support.md_chunk_0)
- 01_attendance_policy.md (01_attendance_policy.md_chunk_0)
Use code with caution.

3. Unanswerable Question (Strict Refusal)

When the requested information is not present in docs/, the system refuses to guess and returns no citations.
Command:
bash
uv run src/ask.py "Who won the 2026 World Cup?"
Use code with caution.
Output:
text
=== ANSWER ===
I don't know.

=== CITATIONS ===
None (Refusal)
Use code with caution.

4. Retrieval Evaluation Run (src/eval.py)

Command:
bash
uv run src/eval.py
Use code with caution.
Output:
text
Embedding 20 golden questions in 1 batch...

====================================================
RETRIEVAL EVALUATION REPORT (v0 vs v1 - Recall@5)
====================================================
Total Golden Questions: 20
v0 Strategy: Dense cosine similarity only (gemini-embedding-001)
v1 Strategy: Hybrid scoring (0.80 * cosine similarity + 0.20 * keyword overlap)

Overall Recall@5 (v0): 0.800
Overall Recall@5 (v1): 0.950
Net Improvement:       +0.150

uv run src/ask.py "What is the minimum attendance required to remain eligible for the final examination?"
uv run src/ask.py "What is polymorphism in Python?"
uv run src/ask.py "What is the campus parking fee for enrolled students?"


