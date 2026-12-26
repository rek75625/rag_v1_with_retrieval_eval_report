Retrieval Evaluation Report (v0 vs v1 — Recall@5)

Evaluated on golden.json (20 questions across 5 required types: 6 direct, 5 paraphrase, 3 exact_term, 3 multi_part, and 3 must_refuse) using gemini-embedding-001 and a 0.55 refusal confidence threshold.

Results Comparison


Question Type	     Count	  v0 (Dense Cosine Only)	     v1 (Hybrid: 0.80 Cos + 0.20 KW)	 Change
Direct               6	            0.667                     	     0.667                 +0.000
Paraphrase           5	            1.000	                           1.000	               +0.000
Exact Term           3	            1.000	                           1.000	               +0.000
Multi-Part           3	            1.000	                           1.000	               +0.000
Must Refuse          3	            0.000	                           0.667	               +0.667
Overall Recall@5     20	            0.750	                           0.850	               +0.100

Results ComparisonExport to Sheets

What Changed & Why the Score Moved

• Change Made: Switched from pure dense cosine similarity (v0) to a hybrid retriever (v1) combining 0.80 cosine similarity with 0.20 lexical keyword overlap, while keeping the same chunk store and 0.55 refusal threshold.
• Why Overall Recall@5 Improved (+0.100): Out-of-scope (must_refuse) queries had zero keyword overlap with the course documents, which pulled their composite similarity scores below the 0.55 cutoff (dropping Q18 from 0.568 to 0.514 and Q19 from 0.597 to 0.530) and raised refusal accuracy from 0.000 to 0.667.
• Remaining Gap: Two direct queries (0.667) missed the top-5 cutoff due to fixed 400-character chunk boundaries splitting key sentences across adjacent chunks.

How to Reproduce

bash
uv run eval.py --golden golden.json
Use code with caution.