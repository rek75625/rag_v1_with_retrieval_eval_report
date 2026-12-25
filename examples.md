# Example Runs

Below are sample inputs and outputs demonstrating grounded answers with chunk citations, multi-file synthesis, and strict refusals when information is missing from `docs/`.

---

## 1. Direct Fact Lookup (Single Source)

**Command:**
```bash
uv run ask.py "How many days do customers have to request a refund?"
```

**Output:**
```text
=== ANSWER ===
Customers have 30 days from the purchase date to request a full refund, provided the item is unused and in its original packaging.

=== CITATIONS ===
- refund_policy.md (refund_policy.md_chunk_0)
```

---

## 2. Multi-Chunk / Multi-Document Answer

**Command:**
```bash
uv run ask.py "What are the support hours and how do I escalate an urgent issue?"
```

**Output:**
```text
=== ANSWER ===
Standard customer support operates Monday through Friday from 9:00 AM to 6:00 PM. For urgent production issues outside business hours, submit a priority ticket through the enterprise portal to reach the on-call engineer.

=== CITATIONS ===
- support_guide.txt (support_guide.txt_chunk_1)
- escalation_sla.md (escalation_sla.md_chunk_0)
```

---

## 3. Unanswerable Question (Strict Refusal)

When the answer does not exist in `docs/`, the model refuses to guess and returns an empty citation list.

**Command:**
```bash
uv run ask.py "Who won the 2026 World Cup?"
```

**Output:**
```text
=== ANSWER ===
I don't know.

=== CITATIONS ===
None (Refusal)
```

---

## 4. Evaluation Script Run (`eval.py`)

**Command:**
```bash
uv run eval.py
```

**Output:**
```text
--- Testing v0 (800 chars, no title) ---
  [q1] PASS -> Customers have 30 days from the purchase date to request a f...
  [q2] FAIL -> I don't know....
  [q3] PASS -> I don't know....

--- Testing v1 (400 chars + title) ---
  [q1] PASS -> Customers have 30 days from the purchase date to request a f...
  [q2] PASS -> Standard customer support operates Monday through Friday fro...
  [q3] PASS -> I don't know....

=== FINAL RESULTS ===
v0 -> Recall@5: 50% | Accuracy: 67%
v1 -> Recall@5: 100% | Accuracy: 100%
```
