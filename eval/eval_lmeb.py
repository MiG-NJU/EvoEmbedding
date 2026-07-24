import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

from tqdm import tqdm

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.client import EvoEmbeddingClient
from model.evo_embedding import EvoRAGConfig


TASKS = {
    "ESGReports": {
        "folder": "Semantic/ESG-Reports",
        "subset": "ESG-Reports",
    },
    "PeerQA": {
        "folder": "Semantic/PeerQA",
        "subset": "PeerQA",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate EvoEmbedding on selected LMEB retrieval tasks.")
    parser.add_argument("--data_root", default="LMEB/eval_data", help="Path to LMEB/eval_data.")
    parser.add_argument("--tasks", default="ESGReports,PeerQA", help="Comma-separated task names.")
    parser.add_argument("--model_path", default="MiG-NJU/EvoEmbedding-0.8B", help="EvoEmbedding checkpoint path or HF repo.")
    parser.add_argument("--tokenizer_name", default=None, help="Tokenizer/base model path. Defaults to checkpoint config.")
    parser.add_argument("--rag_sentence_num", type=int, default=64, help="Number of retrieved candidates to return.")
    parser.add_argument("--output_path", default="output/lmeb_eval/results.json", help="Output JSON path.")
    parser.add_argument("--native", action="store_true", help="Use native embedding mode.")
    return parser.parse_args()


def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_qrels(path: str) -> Dict[str, Dict[str, int]]:
    qrels = {}
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t", fieldnames=["query-id", "corpus-id", "score"])
        for row in reader:
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    return qrels


def load_task(data_root: str, task_name: str):
    if task_name not in TASKS:
        raise ValueError(f"Unsupported LMEB task: {task_name}. Supported tasks: {sorted(TASKS)}")

    task_cfg = TASKS[task_name]
    folder = os.path.join(data_root, task_cfg["folder"])
    queries = {str(row["id"]): row["text"] for row in read_jsonl(os.path.join(folder, "queries.jsonl"))}
    corpus = {
        str(row["id"]): ((row.get("title") or "") + " " + (row.get("text") or "")).strip()
        for row in read_jsonl(os.path.join(folder, "corpus.jsonl"))
    }
    qrels = load_qrels(os.path.join(folder, "qrels.tsv"))

    candidate_mapping = {}
    for row in read_jsonl(os.path.join(folder, "candidates.jsonl")):
        candidate_mapping[str(row["scene_id"])] = [str(doc_id) for doc_id in row["candidate_doc_ids"]]

    return task_cfg["subset"], corpus, queries, qrels, candidate_mapping


def compute_metrics(relevant_docs: Dict[str, int], ranked_doc_ids: Sequence[str], k_values: Sequence[int]):
    num_relevant = sum(1 for rel in relevant_docs.values() if rel > 0)
    hits = [1 if relevant_docs.get(doc_id, 0) > 0 else 0 for doc_id in ranked_doc_ids]
    metrics = {}

    for k in k_values:
        top_hits = hits[:k]
        denom = min(num_relevant, k)
        if denom == 0:
            metrics[f"R_cap_at_{k}"] = None
            metrics[f"ndcg_at_{k}"] = None
            metrics[f"mrr_at_{k}"] = None
            continue

        metrics[f"R_cap_at_{k}"] = sum(top_hits) / denom
        dcg = sum(hit / __import__("math").log2(rank + 2) for rank, hit in enumerate(top_hits) if hit)
        idcg = sum(1.0 / __import__("math").log2(rank + 2) for rank in range(min(num_relevant, k)))
        metrics[f"ndcg_at_{k}"] = dcg / idcg if idcg > 0 else 0.0

        rr = 0.0
        for rank, hit in enumerate(top_hits, start=1):
            if hit:
                rr = 1.0 / rank
                break
        metrics[f"mrr_at_{k}"] = rr

    return metrics


def average_metrics(rows: Sequence[Dict[str, Optional[float]]]):
    keys = sorted({key for row in rows for key in row})
    averaged = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        averaged[key] = round(sum(values) / len(values), 5) if values else 0.0
    return averaged


def summarize_by_task(rows: Sequence[dict]):
    summary = {}
    for row in rows:
        summary[row["task"]] = {
            "micro_avg_global": row["metrics"],
            "macro_avg_subsets": row["metrics"],
            "_details": {
                "total_queries": row["num_queries"],
                "num_subsets": 1,
                "subsets": {
                    row["subset"]: {
                        "queries": row["num_queries"],
                        "metrics": row["metrics"],
                    }
                },
            },
        }
    return summary


def retrieve_indices(model: EvoEmbeddingClient, query: str, memories: Sequence[str], top_k: int, native: bool):
    messages = []
    for memory in memories:
        messages.extend(
            [
                {"role": "user", "content": memory},
                {"role": "assistant", "content": ""},
            ]
        )
    messages.append({"role": "user", "content": query})
    return model.send_message_retrieve(messages, top_k, native=native, _sorted=False)


def evaluate_task(model, data_root: str, task_name: str, rag_sentence_num: int, native: bool):
    subset, corpus, queries, qrels, candidate_mapping = load_task(data_root, task_name)
    k_values = [1, 5, 10, 25, 50]
    metric_rows = []
    details = []

    for qid, query in tqdm(queries.items(), desc=task_name):
        candidate_doc_ids = [doc_id for doc_id in candidate_mapping.get(qid, list(corpus)) if doc_id in corpus]
        memories = [corpus[doc_id] for doc_id in candidate_doc_ids]
        retrieved = retrieve_indices(model, query, memories, rag_sentence_num, native=native)
        ranked_doc_ids = [candidate_doc_ids[idx] for idx in retrieved if isinstance(idx, int) and 0 <= idx < len(candidate_doc_ids)]
        metrics = compute_metrics(qrels.get(qid, {}), ranked_doc_ids, k_values)
        metric_rows.append(metrics)
        details.append(
            {
                "query_id": qid,
                "query": query,
                "num_candidates": len(candidate_doc_ids),
                "retrieved_doc_ids": ranked_doc_ids,
                "gold_doc_ids": [doc_id for doc_id, rel in qrels.get(qid, {}).items() if rel > 0],
                "metrics": metrics,
            }
        )

    return {
        "task": task_name,
        "memory_type": "LMEB_Semantic",
        "subset": subset,
        "num_queries": len(queries),
        "num_corpus": len(corpus),
        "metrics": average_metrics(metric_rows),
        "details": details,
    }


def main():
    args = parse_args()
    config = EvoRAGConfig.from_pretrained(args.model_path)
    tokenizer_name = args.tokenizer_name or config.base_model_name_or_path
    model = EvoEmbeddingClient(model_path=args.model_path, tokenizer_name=tokenizer_name)

    task_names = [task.strip() for task in args.tasks.split(",") if task.strip()]
    rows = [
        evaluate_task(model, args.data_root, task_name, args.rag_sentence_num, args.native)
        for task_name in task_names
    ]
    result = {
        "config": vars(args) | {"tokenizer_name": tokenizer_name},
        "num_subset_tasks": len(rows),
        "subset_results": rows,
        "summary_by_task": summarize_by_task(rows),
    }

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=4)

    summary_path = args.output_path.replace(".json", "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "summary_by_task": result["summary_by_task"],
                "config": result["config"],
            },
            handle,
            ensure_ascii=False,
            indent=4,
        )
    print(f"Saved results to {args.output_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
