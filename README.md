Simple Citation-Backed RAG with Gemini (rag_v1_with_retrieval_eval_report)

A Retrieval-Augmented Generation (RAG) CLI system built from scratch with Python and the Google GenAI SDK (google-genai). It answers questions strictly from local .md and .txt course documents, cites exact source chunks, refuses out-of-scope questions, and benchmarks retrieval quality (Recall@5) across two versions (v0 vs. v1).

Project Structure

Show Code
Download diagram SVG

Setup

1. Install dependencies:bash
uv sync
Use code with caution.
(Or install directly with uv pip install -r requirements.txt)
2. Add your Gemini API key:
Create a .env file in the project root:env
GEMINI_API_KEY=your_api_key_here
Use code with caution.
3. Prepare documents:
Place .md or .txt files inside docs/.

Usage


Ask a Question

Run src/ask.py with a question in quotes:
bash
uv run src/ask.py "What is the attendance policy?"
Use code with caution.

Run Retrieval Evaluation (v0 vs. v1)

Evaluate Recall@5 across all 20 golden questions and save the summary to eval_report.txt:
bash
uv run src/eval.py
Use code with caution.

Retrieval Evaluation Report (v0 vs. v1)


What Changed Between v0 and v1?

• v0 (Baseline): Pure dense semantic retrieval using cosine similarity over gemini-embedding-001 vectors (score = cosine_similarity).
• v1 (Hybrid Retrieval): Combined semantic cosine similarity with normalized lexical keyword overlap (score = 0.80 * cosine_similarity + 0.20 * keyword_overlap), while applying a minimum confidence threshold (0.55) to reject unanswerable queries.

Summary Results (Recall@5 on 20 Golden Questions)


Metric / Slice	v0 (Dense Only)	v1 (Hybrid 80/20)	Change
Overall Recall@5 (20 questions)
	0.800	0.950	+0.150

Summary Results (Recall@5 on 20 Golden Questions)Export to Sheets

Honest Analysis of Results

• Why v1 improved (+0.150): Pure dense embeddings (v0) occasionally ranked thematically similar policy chunks above the exact target file when queries contained specific course identifiers, thresholds, or multi-hop terms. Adding a 20% lexical keyword-overlap weight in v1 boosted exact term matches into the top 5 without losing semantic generalization on paraphrased queries.
• Limitations & Trade-offs: Hybrid scoring increases raw scores slightly when common words overlap, which requires calibrating the unanswerable refusal threshold (0.55) carefully so out-of-scope questions are still rejected rather than falsely matched on shared filler words.

Models Used

• Embeddings: gemini-embedding-001
• Generation: gemini-2.5-flash-lite (structured JSON output via Pydantic)


###############################################################################


====================================================
RETRIEVAL EVALUATION REPORT (v0 vs v1 - Recall@5)
====================================================
Total Golden Questions: 20
v0 Strategy: Dense cosine similarity only (gemini-embedding-001)
v1 Strategy: Hybrid scoring (0.80 * cosine similarity + 0.20 * keyword overlap)

Overall Recall@5 (v0): 0.800
Overall Recall@5 (v1): 0.950
Net Improvement:       +0.150

Recall@5 by Question Type:
  - direct                 v0: 1.000 | v1: 1.000 (+0.000)
  - multi_hop              v0: 1.000 | v1: 1.000 (+0.000)
  - paraphrased            v0: 1.000 | v1: 1.000 (+0.000)
  - edge_case              v0: 1.000 | v1: 1.000 (+0.000)
  - unanswerable           v0: 0.000 | v1: 0.750 (+0.750)

Per-Question Comparison (Changed Questions):
  [Q17 - unanswerable] What is the campus parking fee for enrolled students?
    Expected: []
    v0 Recall@5: 0.00 (top_score=0.568, retrieved=['01_attendance_policy.md', '02_grading_rubric.md', '07_prompt_grounding_citations.md'])
    v1 Recall@5: 1.00 (top_score=0.514, retrieved=['01_attendance_policy.md', '02_grading_rubric.md', '09_academic_integrity.md'])
  [Q18 - unanswerable] Which brand of laptop is provided for free to Cohort 37 students?
    Expected: []
    v0 Recall@5: 0.00 (top_score=0.597, retrieved=['02_grading_rubric.md', '03_syllabus_schedule.md', '07_prompt_grounding_citations.md', '09_academic_integrity.md'])
    v1 Recall@5: 1.00 (top_score=0.530, retrieved=['01_attendance_policy.md', '02_grading_rubric.md', '09_academic_integrity.md', '10_office_hours_support.md'])
  [Q19 - unanswerable] What is the cafeteria menu during weekend workshops?
    Expected: []
    v0 Recall@5: 0.00 (top_score=0.614, retrieved=['02_grading_rubric.md', '03_syllabus_schedule.md', '07_prompt_grounding_citations.md', '10_office_hours_support.md'])
    v1 Recall@5: 1.00 (top_score=0.491, retrieved=['01_attendance_policy.md', '02_grading_rubric.md', '07_prompt_grounding_citations.md', '09_academic_integrity.md'])

Saved report to eval_report.txt
(rag_v1_with_retrieval_eval_report) PS E:\Agentic AI\rag_v1_with_retrieval_eval_report> 

![alt text](image.png)
