"""Run paired RAG/baseline evaluation and save genuine model outputs."""
import csv
import json
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.chatbot import CampusReadyBot

ROOT = Path(__file__).resolve().parents[1]


def main(top_k: int = 4):
    load_dotenv(ROOT / ".env")
    questions = json.loads((ROOT / "evaluation/questions.json").read_text(encoding="utf-8"))
    bot = CampusReadyBot(
        documents_dir=ROOT / "data/documents",
        cache_path=ROOT / ".cache/document_embeddings.npy",
    )
    rows = []
    hits = 0
    top_scores = []

    out = ROOT / "evaluation/results"
    out.mkdir(parents=True, exist_ok=True)
    results_json = out / "evaluation_results.json"

    for item in questions:
        q = item["question"]
        expected = item.get("expected_source")
        print(f"Evaluating {item['id']}/{len(questions)}: {q}", flush=True)
        rag = bot.answer(q, use_rag=True, top_k=top_k)
        time.sleep(5.0)
        base = bot.answer(q, use_rag=False)
        time.sleep(5.0)

        retrieved_sources = [h["source"] for h in rag["sources"]]
        hit_at_k = expected in retrieved_sources if expected else None
        if hit_at_k:
            hits += 1
        top_score = round(rag["sources"][0]["score"], 4) if rag["sources"] else 0.0
        top_scores.append(top_score)

        rows.append({
            "id": item["id"],
            "question": q,
            "expected_source": expected or "",
            "retrieval_hit_at_k": hit_at_k,
            "top_source": rag["sources"][0]["source"] if rag["sources"] else "",
            "top_score": top_score,
            "rag_answer": rag["answer"],
            "non_rag_answer": base["answer"],
            "retrieved_sources": json.dumps(
                [
                    {"source": h["source"], "chunk_id": h["chunk_id"], "score": round(h["score"], 4)}
                    for h in rag["sources"]
                ],
                ensure_ascii=False,
            ),
            "relevance_assessment": "Review manually against the question and retrieved passages.",
            "correctness_assessment": "Review manually against the included knowledge base.",
            "rag_improved": "Requires human review",
        })
        results_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out / "evaluation_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    hit_rate = hits / len(rows) if rows else 0.0
    mean_top_score = sum(top_scores) / len(top_scores) if top_scores else 0.0
    summary_lines = [
        "# Evaluation Results Summary",
        "",
        f"- **Questions evaluated:** {len(rows)}",
        f"- **Knowledge base:** {len(bot.documents)} documents, {len(bot.chunks)} chunks",
        f"- **Top-K:** {top_k}",
        f"- **LLM model:** `{bot.llm.model}`",
        f"- **Retrieval Hit@{top_k}:** {hits}/{len(rows)} ({hit_rate:.1%})",
        f"- **Mean Top-1 Cosine Similarity:** {mean_top_score:.4f}",
        "",
        "| ID | Question | Expected Source | Top Retrieved Source | Hit@K | Top Score |",
        "|---:|---|---|---|:---:|---:|",
    ]
    for r in rows:
        hit_str = "Yes" if r["retrieval_hit_at_k"] else "No"
        summary_lines.append(
            f"| {r['id']} | {r['question']} | `{r['expected_source']}` | `{r['top_source']}` | {hit_str} | {r['top_score']:.4f} |"
        )
    (out / "evaluation_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} paired results to {out} (Hit@{top_k}: {hits}/{len(rows)})")


if __name__ == "__main__":
    main()
