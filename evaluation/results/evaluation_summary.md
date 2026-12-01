# Evaluation Results Summary

- **Questions evaluated:** 12
- **Knowledge base:** 22 documents, 50 chunks
- **Top-K:** 4
- **LLM model:** `qwen/qwen3.8-27b` (via Groq API)
- **Retrieval Hit@4:** 12/12 (100.0%)
- **Retrieval Hit@1:** 12/12 (100.0%)
- **Mean Top-1 Cosine Similarity:** 0.6637
- **RAG vs. Baseline Summary:** 11/12 clear RAG wins + 1 partial win (Q3, where `03_spaced_repetition.md::chunk-1` fell outside Top-4). RAG answers stayed grounded in CampusReady's named protocols and finished cleanly within the 450-token limit (0/12 truncated), whereas 10/12 baseline non-RAG answers produced verbose generic lists that hit the 450-token limit mid-sentence/mid-table.

| ID | Question | Expected Source | Top Retrieved Source | Top Score | Hit@4 | RAG Improved? |
|---:|---|---|---|---:|:---:|---|
| 1 | How should I create a realistic weekly study timetable? | `01_weekly_planning.md` | `01_weekly_planning.md` | 0.7876 | Yes | Yes |
| 2 | What is active recall, and how can I use it? | `02_active_recall.md` | `02_active_recall.md` | 0.7132 | Yes | Yes |
| 3 | How does spaced repetition help long-term memory? | `03_spaced_repetition.md` | `03_spaced_repetition.md` | 0.6585 | Yes | Partial/Yes |
| 4 | What should I do when I have several deadlines in the same week? | `04_deadline_management.md` | `04_deadline_management.md` | 0.5669 | Yes | Yes |
| 5 | How can I take useful notes during a lecture? | `05_lecture_note_taking.md` | `05_lecture_note_taking.md` | 0.6820 | Yes | Yes |
| 6 | What is the difference between rereading and retrieval practice? | `06_retrieval_vs_rereading.md` | `06_retrieval_vs_rereading.md` | 0.7187 | Yes | Yes |
| 7 | How can I reduce distractions while studying? | `07_focus_and_distractions.md` | `07_focus_and_distractions.md` | 0.6538 | Yes | Yes |
| 8 | What is a practical method for breaking down a large assignment? | `08_large_assignments.md` | `08_large_assignments.md` | 0.5372 | Yes | Yes |
| 9 | How should I prepare for an exam over two weeks? | `09_two_week_exam_plan.md` | `09_two_week_exam_plan.md` | 0.6760 | Yes | Yes |
| 10 | What should I do if I do not understand a topic after studying it? | `10_when_a_topic_is_unclear.md` | `10_when_a_topic_is_unclear.md` | 0.5117 | Yes | Yes |
| 11 | How can group study sessions be made productive? | `11_productive_group_study.md` | `11_productive_group_study.md` | 0.7793 | Yes | Yes |
| 12 | How can I avoid burnout during a demanding semester? | `12_avoiding_burnout.md` | `12_avoiding_burnout.md` | 0.6795 | Yes | Yes |
