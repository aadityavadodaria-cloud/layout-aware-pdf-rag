"""Quality and latency benchmark for the local RAG pipeline.

Run from the project root:
    python app/benchmark.py
    python app/benchmark.py --runs 3 --warmup 1
    python app/benchmark.py --limit 2 --out benchmark_output/smoke

The benchmark uses the questions in app/benchmark_questions.json and writes
TXT, Markdown, JSON, and CSV results under benchmark_output/v2/ by default.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
DEFAULT_QUESTIONS = APP / "benchmark_questions.json"
DEFAULT_PIPELINE = APP / "rag_v2.py"
REFUSAL_MARKERS = (
    "don't have enough information",
    "do not have enough information",
    "not enough information in the document",
    "cannot find this information",
    "could not find this information",
)
NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90",
}


def load_pipeline(path: Path):
    path = path.resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("rag_pipeline_under_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load RAG pipeline: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize(text: Any) -> str:
    value = str(text or "").lower().replace("’", "'").replace("–", "-").replace("—", "-")
    value = re.sub(r"(?<=\d),(?=\d{3})", "", value)
    value = re.sub(r"\b(" + "|".join(NUMBER_WORDS) + r")\b",
                   lambda match: NUMBER_WORDS[match.group(1)], value)
    value = re.sub(r"\b0(\d)\b", r"\1", value)
    return re.sub(r"\s+", " ", value).strip()


def has_pattern(pattern: str, text: str) -> bool:
    try:
        return re.search(pattern, text, flags=re.IGNORECASE) is not None
    except re.error as exc:
        raise ValueError(f"Invalid answer-check pattern {pattern!r}: {exc}") from exc


def evidence_present(text: str, snippet: str, threshold: float = 0.85) -> bool:
    """Match a source snippet exactly or by high token overlap in a short window."""
    doc = re.findall(r"[a-z0-9]+", normalize(text))
    wanted = re.findall(r"[a-z0-9]+", normalize(snippet))
    if not doc or not wanted:
        return False
    if " " + " ".join(wanted) + " " in " " + " ".join(doc) + " ":
        return True
    if len(wanted) < 6:
        return False
    required = Counter(wanted)
    width = max(len(wanted), math.ceil(len(wanted) * 1.5))
    for start in range(max(1, len(doc) - width + 1)):
        overlap = sum((required & Counter(doc[start:start + width])).values())
        if overlap / len(wanted) >= threshold:
            return True
    return False


def mean(values):
    values = [float(value) for value in values if value is not None]
    return statistics.fmean(values) if values else None


def percentile(values, p: float):
    values = sorted(float(value) for value in values if value is not None)
    if not values:
        return None
    return values[max(0, math.ceil(p / 100 * len(values)) - 1)]


def format_value(value, percent: bool = False):
    if value is None:
        return "n/a"
    return f"{100 * value:.1f}%" if percent else f"{value:.2f}"


def grade_answer(item: dict, answer: str, refusal: bool) -> dict:
    if not item.get("answerable", True):
        passed = refusal
        return {"passed": passed, "failure": None if passed else "answered_unanswerable_question",
                "required_groups_hit": 0, "required_groups_total": 0,
                "forbidden_patterns_hit": []}

    checked_answer = normalize(answer)
    groups = item.get("required", [])
    group_hits = [any(has_pattern(pattern, checked_answer) for pattern in group) for group in groups]
    forbidden = [pattern for pattern in item.get("forbidden", [])
                 if has_pattern(pattern, checked_answer)]
    passed = bool(groups) and all(group_hits) and not forbidden and not refusal
    if refusal:
        failure = "false_refusal"
    elif forbidden:
        failure = "forbidden_answer_content"
    elif not all(group_hits):
        failure = "missing_required_fact"
    else:
        failure = None
    return {"passed": passed, "failure": failure,
            "required_groups_hit": sum(group_hits), "required_groups_total": len(groups),
            "forbidden_patterns_hit": forbidden}


def collect_retrieval(item: dict, output: dict, page_offset: int | None) -> dict:
    candidates = output.get("ranked_candidates") or []
    contexts = output.get("contexts") or []
    evidence = item.get("evidence", [])
    def matches_source(entry):
        return not item.get("source") or entry.get("source") == item["source"]
    candidate_texts = [str(candidate.get("document", candidate.get("text", ""))) if matches_source(candidate) else ""
                       for candidate in candidates]
    context_texts = [str(context.get("text", "")) if matches_source(context) else "" for context in contexts]

    matching_ranks = []
    for rank, text in enumerate(candidate_texts, start=1):
        if any(evidence_present(text, snippet) for snippet in evidence):
            matching_ranks.append(rank)
    first_rank = min(matching_ranks) if matching_ranks else None
    evidence_hits = sum(any(evidence_present(text, snippet) for text in candidate_texts)
                        for snippet in evidence)
    context_hits = sum(any(evidence_present(text, snippet) for text in context_texts)
                       for snippet in evidence)
    relevant_context_chunks = sum(any(evidence_present(text, snippet) for snippet in evidence)
                                  for text in context_texts)
    target_pages = set(item.get("pages", []))
    context_pages = {
        int(context["page"]) - (page_offset or 0)
        for context in contexts
        if matches_source(context) and str(context.get("page", "")).lstrip("-").isdigit()
    }
    denominator = len(evidence)
    return {
        "candidate_count": len(candidates),
        "context_count": len(contexts),
        "evidence_recall_at_20": evidence_hits / denominator if denominator else None,
        "first_evidence_rank": first_rank,
        "hit_at_1": int(first_rank is not None and first_rank <= 1) if denominator else None,
        "hit_at_3": int(first_rank is not None and first_rank <= 3) if denominator else None,
        "hit_at_5": int(first_rank is not None and first_rank <= 5) if denominator else None,
        "hit_at_10": int(first_rank is not None and first_rank <= 10) if denominator else None,
        "context_evidence_recall": context_hits / denominator if denominator else None,
        "context_precision": (relevant_context_chunks / len(context_texts)) if context_texts and denominator else None,
        "expected_page_in_context": int(bool(context_pages & target_pages)) if target_pages else None,
    }


def diagnostic_excerpt(text: str, source: str) -> str:
    # New corpora may contain private information regardless of file name.
    if os.getenv("RAG_REPORT_EXCERPTS") == "1":
        return text[:450]
    return "[excerpt withheld; inspect the source page locally]"


def capture_ollama_calls():
    import ollama

    original = ollama.chat
    calls = []

    def wrapped(*args, **kwargs):
        response = original(*args, **kwargs)
        get = response.get if isinstance(response, dict) else lambda key, default=None: getattr(response, key, default)
        calls.append({
            "prompt_tokens": get("prompt_eval_count"),
            "output_tokens": get("eval_count"),
            "generation_ns": get("eval_duration"),
            "done_reason": get("done_reason"),
        })
        return response

    ollama.chat = wrapped
    return ollama, original, calls


def run_once(rag, item: dict, chat_calls: list) -> dict:
    call_start = len(chat_calls)
    started = time.perf_counter()
    output = rag.ask_question(item["question"])
    elapsed = time.perf_counter() - started
    answer = str(output.get("answer", ""))
    normalized = normalize(answer)
    refusal = any(marker in normalized for marker in REFUSAL_MARKERS)
    calls = chat_calls[call_start:]
    llm = {key: sum(c.get(key) or 0 for c in calls) or None
           for key in ("prompt_tokens", "output_tokens", "generation_ns")}
    grading = grade_answer(item, answer, refusal)
    return {
        "answer": answer,
        "refused": refusal,
        "passed": grading["passed"],
        "failure": grading["failure"],
        "required_groups_hit": grading["required_groups_hit"],
        "required_groups_total": grading["required_groups_total"],
        "forbidden_patterns_hit": grading["forbidden_patterns_hit"],
        "latency_s": elapsed,
        "retrieval_s": (output.get("timings") or {}).get("retrieval"),
        "rerank_s": (output.get("timings") or {}).get("rerank"),
        "generation_s": (output.get("timings") or {}).get("generation"),
        "prompt_tokens": llm.get("prompt_tokens"),
        "output_tokens": llm.get("output_tokens"),
        "generation_tokens_per_s": (
            llm["output_tokens"] / (llm["generation_ns"] / 1e9)
            if llm.get("output_tokens") and llm.get("generation_ns") else None
        ),
        "truncated": any(c.get("done_reason") == "length" for c in calls),
        "model_calls": len(calls),
        "output": output,
    }


def calibrate_page_offsets(records: list, questions: list, default_source: str):
    offsets_by_source = {}
    missing_by_question = {}
    source_counts = {}
    for item in questions:
        source = item.get("source") or default_source
        if source in source_counts:
            continue
        matched = [record for record in records
                   if source.lower() in str(record["metadata"].get("source", "")).lower()]
        source_counts[source] = len(matched)
        offsets = Counter()
        for question in questions:
            if (question.get("source") or default_source) != source:
                continue
            evidence = question.get("evidence", [])
            matching_records = [record for record in matched
                                if any(evidence_present(record["document"], snippet)
                                       for snippet in evidence)]
            missing = [snippet for snippet in evidence
                       if not any(evidence_present(record["document"], snippet)
                                  for record in matched)]
            if missing:
                missing_by_question[question["id"]] = missing
            if len(question.get("pages", [])) == 1:
                for record in matching_records:
                    page = record["metadata"].get("page")
                    if str(page).isdigit():
                        offsets[int(page) - question["pages"][0]] += 1
        offsets_by_source[source] = offsets.most_common(1)[0][0] if offsets else 0
    return offsets_by_source, missing_by_question, source_counts


def failure_diagnosis(item: dict, run: dict, retrieval: dict, indexed_missing: list) -> str | None:
    if run["passed"]:
        return None
    if indexed_missing:
        return ("Indexing/extraction: expected evidence is missing from this PDF's indexed chunks. "
                "Check PDF text or table extraction, chunk boundaries, page metadata, and re-index the source.")
    if not item.get("answerable", True):
        return ("Abstention: the question has no supported answer, but the model answered. "
                "Tighten evidence sufficiency checks and make the prompt refuse unsupported details.")
    if run["truncated"]:
        return "Generation reached the output token limit. Inspect the final answer for missing fields."
    if retrieval.get("evidence_recall_at_20") is None:
        return "Review the answer manually. No reference passage was provided for retrieval scoring."
    if retrieval["evidence_recall_at_20"] < 1:
        return ("Retrieval/ranking: expected evidence is indexed but missing from the returned top 20. "
                "Review query expansion, lexical terms, source filtering, and candidate/rerank limits.")
    if retrieval.get("context_evidence_recall", 0) < 1:
        return ("Context assembly: retrieval found the evidence, but some of it was left out of the prompt. "
                "Review final ranking, neighbor expansion, and the context chunk/character budget.")
    if run["refused"]:
        return ("Answer generation: supporting evidence reached the prompt, but the model refused. "
                "Clarify that the supplied matching passage is sufficient evidence to answer.")
    if run["forbidden_patterns_hit"]:
        return ("Grounding: the answer contains a disallowed claim. Strengthen the answer constraints "
                "and require each value to be supported by the supplied context.")
    return ("Answer completeness: evidence reached the prompt, but the answer missed a required fact. "
            "Ask for the missing fields explicitly or use a short structured answer checklist.")


def run_benchmark(args):
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError("Question file must contain a non-empty JSON list.")
    if len({item.get("id") for item in questions}) != len(questions):
        raise ValueError("Question IDs must be unique.")
    if args.failed_from:
        previous = json.loads(args.failed_from.read_text(encoding="utf-8"))["results"]
        failed = {row["id"]: row["question"] for row in previous if not row["passed"]}
        questions = [q for q in questions if q["id"] in failed and q["question"] == failed[q["id"]]]
        if not questions or len(questions) != len(failed):
            raise ValueError("No failures or mismatched questions in prior results.")
    questions = questions[:args.limit] if args.limit else questions
    if args.corpus:
        # Use a separate persistent index even if the development library is open.
        corpus = args.corpus.resolve(strict=True)
        library = Path(os.getenv("RAG_DOCUMENTS", ROOT / "data/documents/uploads")).resolve()
        if args.pipeline.resolve() != DEFAULT_PIPELINE.resolve() or corpus == library:
            raise ValueError("Use V2 with a separate directory of previously unseen PDFs.")
        docs = {p.name: p for p in corpus.iterdir() if p.suffix.lower() == ".pdf" and p.is_file()}
        if not docs or any(q.get("source") not in docs for q in questions):
            raise ValueError("Each question needs an exact source filename in --corpus.")
        def digest(path):
            with path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()
        known = {digest(p) for p in library.glob("*") if p.is_file() and p.suffix.lower() == ".pdf"}
        if any(digest(p) in known for p in docs.values()):
            raise ValueError("A holdout PDF duplicates a development PDF, even if renamed.")
        os.environ["RAG_DOCUMENTS"] = str(corpus)
        os.environ["RAG_STORAGE"] = str(args.out / "isolated_index")
    rag = load_pipeline(args.pipeline)

    init_started = time.perf_counter()
    state = rag.init()
    startup_s = time.perf_counter() - init_started
    page_offsets, missing_by_question, source_counts = calibrate_page_offsets(
        state["records"], questions, args.source)
    absent_sources = [source for source, count in source_counts.items() if not count]
    if absent_sources:
        indexed = sorted({str(record["metadata"].get("source")) for record in state["records"]})
        raise RuntimeError(f"No indexed chunks match sources {absent_sources}. Indexed sources: {indexed}")

    ollama, original_chat, chat_calls = capture_ollama_calls()
    rows = []
    all_run_latencies = []
    try:
        for index, item in enumerate(questions, start=1):
            for _ in range(args.warmup):
                rag.ask_question(item["question"])

            measured = []
            for _ in range(args.runs):
                measured.append(run_once(rag, item, chat_calls))
            first = measured[0]
            source = item.get("source") or args.source
            retrieval = collect_retrieval(item, first["output"], page_offsets.get(source, 0))
            answers_normalized = {normalize(run["answer"]) for run in measured}
            indexed_missing = missing_by_question.get(item["id"], [])
            row = {
                "id": item["id"],
                "source": source,
                "category": item.get("category", "uncategorized"),
                "question": item["question"],
                "answerable": bool(item.get("answerable", True)),
                "reference": item.get("reference", ""),
                "answer": first["answer"],
                "answer_mode": first["output"].get("answer_mode"),
                "model_calls": first["model_calls"],
                "citations": first["output"].get("citations", []),
                "layout": item.get("layout", "unspecified"),
                "table_s": first["output"].get("timings", {}).get("table"),
                "rewrite_s": first["output"].get("timings", {}).get("rewrite"),
                "passed": first["passed"],
                "failure": first["failure"],
                "pass_rate_across_runs": mean([run["passed"] for run in measured]),
                "answer_stable": len(answers_normalized) == 1,
                "refused": first["refused"],
                "required_groups_hit": first["required_groups_hit"],
                "required_groups_total": first["required_groups_total"],
                "forbidden_patterns_hit": first["forbidden_patterns_hit"],
                **retrieval,
                "latency_mean_s": mean([run["latency_s"] for run in measured]),
                "latency_p95_s": percentile([run["latency_s"] for run in measured], 95),
                "retrieval_mean_s": mean([run["retrieval_s"] for run in measured]),
                "rerank_mean_s": mean([run["rerank_s"] for run in measured]),
                "generation_mean_s": mean([run["generation_s"] for run in measured]),
                "prompt_tokens": first["prompt_tokens"],
                "output_tokens": first["output_tokens"],
                "generation_tokens_per_s": first["generation_tokens_per_s"],
                "truncated": first["truncated"],
                "query_variants": first["output"].get("queries", []),
                "indexed_evidence_missing": indexed_missing,
                "retrieved_candidates": [
                    {"rank": candidate.get("rank"), "source": candidate.get("source"),
                     "page": candidate.get("page"), "score": candidate.get("final_score"),
                     "text": diagnostic_excerpt(str(candidate.get("document", "")),
                                                 str(candidate.get("source", "")))}
                    for candidate in (first["output"].get("ranked_candidates") or [])[:5]
                ],
                "context_snippets": [
                    {"source": context.get("source"), "page": context.get("page"),
                     "text": diagnostic_excerpt(str(context.get("text", "")),
                                                 str(context.get("source", "")))}
                    for context in (first["output"].get("contexts") or [])[:5]
                ],
                "run_answers": [run["answer"] for run in measured],
                "run_latencies_s": [round(run["latency_s"], 4) for run in measured],
            }
            row["diagnosis"] = failure_diagnosis(item, first, retrieval, indexed_missing)
            rows.append(row)
            all_run_latencies.extend(run["latency_s"] for run in measured)
            print(f"[{index}/{len(questions)}] {row['id']} "
                  f"{'PASS' if row['passed'] else 'FAIL ' + str(row['failure'])} "
                  f"{row['latency_mean_s']:.2f}s")
    finally:
        ollama.chat = original_chat

    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "pipeline": str(args.pipeline),
        "corpus": str(args.corpus) if args.corpus else None,
        "questions_file": str(args.questions),
        "default_source": args.source,
        "failed_from": str(args.failed_from) if args.failed_from else None,
        "source_chunks": source_counts,
        "page_offsets": page_offsets,
        "startup_seconds": startup_s,
        "warmup_runs_per_question": args.warmup,
        "measured_runs_per_question": args.runs,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "embedding_model": getattr(rag, "EMBEDDING_MODEL", None),
        "reranker_model": getattr(rag, "RERANKER_MODEL", None),
        "answer_model": getattr(rag, "OLLAMA_MODEL", None),
    }
    report_text = make_report(rows, metadata, all_run_latencies, missing_by_question)
    (args.out / "benchmark_results.txt").write_text(report_text, encoding="utf-8")
    (args.out / "report.md").write_text(report_text, encoding="utf-8")
    results_json = json.dumps({"metadata": metadata, "results": rows},
                              indent=2, ensure_ascii=False)
    (args.out / "results.json").write_text(results_json, encoding="utf-8")
    (args.out / "benchmark_results.json").write_text(results_json, encoding="utf-8")
    fields = list(dict.fromkeys(key for row in rows for key, value in row.items()
                                if not isinstance(value, (dict, list))))
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("\n" + report_text.split("## Per question")[0])
    print(f"Text report saved to {args.out / 'benchmark_results.txt'}")


def make_report(rows: list, metadata: dict, latencies: list, missing: list) -> str:
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    line = [
        "# RAG performance benchmark", "",
        f"Questions: {len(rows)} ({len(answerable)} answerable, {len(unanswerable)} unanswerable)",
        f"Indexed chunks by source: {metadata['source_chunks']} | page offsets: {metadata['page_offsets']}",
        f"Models: embedding `{metadata['embedding_model']}`, reranker `{metadata['reranker_model']}`, "
        f"answer `{metadata['answer_model']}`", "",
        "## Quality and retrieval", "",
        "| Metric | Result |", "|---|---:|",
        f"| First-run answer pass rate | {format_value(mean([row['passed'] for row in rows]), True)} |",
        f"| Answerable accuracy | {format_value(mean([row['passed'] for row in answerable]), True)} |",
        f"| Correct refusal rate | {format_value(mean([row['passed'] for row in unanswerable]), True)} |",
        f"| Pass rate across repeated runs | {format_value(mean([row['pass_rate_across_runs'] for row in rows]), True)} |",
        f"| Stable answer rate | {format_value(mean([row['answer_stable'] for row in rows]) if metadata['measured_runs_per_question'] > 1 else None, True)} |",
        f"| Evidence recall in returned candidates (up to 20) | {format_value(mean([row['evidence_recall_at_20'] for row in answerable]), True)} |",
        f"| Hit@1 | {format_value(mean([row['hit_at_1'] for row in answerable]), True)} |",
        f"| Hit@3 | {format_value(mean([row['hit_at_3'] for row in answerable]), True)} |",
        f"| Hit@5 | {format_value(mean([row['hit_at_5'] for row in answerable]), True)} |",
        f"| Context evidence recall | {format_value(mean([row['context_evidence_recall'] for row in answerable]), True)} |",
        f"| Context precision | {format_value(mean([row['context_precision'] for row in answerable]), True)} |",
        f"| Expected page in context | {format_value(mean([row['expected_page_in_context'] for row in answerable]), True)} |",
        "", "## Performance", "", "| Metric | Result |", "|---|---:|",
        f"| Pipeline initialization | {metadata['startup_seconds']:.2f} s |",
        f"| End-to-end latency, mean | {format_value(mean(latencies))} s |",
        f"| End-to-end latency, median | {format_value(statistics.median(latencies) if latencies else None)} s |",
        f"| End-to-end latency, p95 | {format_value(percentile(latencies, 95))} s |",
        f"| Retrieval stage, mean | {format_value(mean([row['retrieval_mean_s'] for row in rows]))} s |",
        f"| Reranking stage, mean | {format_value(mean([row['rerank_mean_s'] for row in rows]))} s |",
        f"| Generation stage, mean | {format_value(mean([row['generation_mean_s'] for row in rows]))} s |",
        f"| Generation throughput | {format_value(mean([row['generation_tokens_per_s'] for row in rows]))} tokens/s |",
        "", "## By category", "", "| Category | Questions | Pass rate |", "|---|---:|---:|",
    ]
    for category in dict.fromkeys(row["category"] for row in rows):
        group = [row for row in rows if row["category"] == category]
        line.append(f"| {category} | {len(group)} | {format_value(mean([row['passed'] for row in group]), True)} |")
    if any(r["layout"] != "unspecified" for r in rows):
        line.extend(["", "## By PDF layout", "", "| Layout | Questions | Pass rate | Mean latency |",
                     "|---|---:|---:|---:|"])
        for label in dict.fromkeys(r["layout"] for r in rows):
            group = [r for r in rows if r["layout"] == label]
            line.append(f"| {label} | {len(group)} | {format_value(mean([r['passed'] for r in group]), True)} "
                        f"| {mean([r['latency_mean_s'] for r in group]):.2f} s |")
    line.extend(["", "## Per question", "", "| ID | Pass | Retrieval hit@5 | Context recall | Mean latency | Failure |",
                 "|---|---:|---:|---:|---:|---|"])
    for row in rows:
        line.append(f"| {row['id']} | {'yes' if row['passed'] else 'no'} "
                    f"| {format_value(row['hit_at_5'], True)} "
                    f"| {format_value(row['context_evidence_recall'], True)} "
                    f"| {format_value(row['latency_mean_s'])} s "
                    f"| {row['failure'] or ''} |")
    if metadata.get("failed_from"):
        line.extend(["", "## Retry details", "", f"Previous results: {metadata['failed_from']}", ""])
        for row in rows:
            line.extend([f"**{row['id']} — {row['question']}**", "",
                         f"- Answer: {row['answer']}", f"- Reference: {row['reference']}",
                         f"- Source: {row['source']}", ""])
    failures = [row for row in rows if not row["passed"]]
    if failures:
        line.extend(["", "### Failed answers", ""])
        for row in failures:
            line.extend([f"**{row['id']} — {row['question']}**", "",
                         f"- Source: {row['source']}",
                         f"- Expected: {row['reference']}",
                         f"- Got: {' '.join(row['answer'].split())[:500]}",
                         f"- Failure: {row['failure']}",
                         f"- Diagnosis and next fix: {row['diagnosis']}"])
            if row["indexed_evidence_missing"]:
                line.append(f"- Evidence missing from index: {'; '.join(row['indexed_evidence_missing'])}")
            if row["query_variants"]:
                line.append(f"- Search queries: {' | '.join(row['query_variants'])}")
            if row["retrieved_candidates"]:
                line.append("- Top retrieved passages:")
                for candidate in row["retrieved_candidates"]:
                    line.append(f"  - rank {candidate['rank']}, {candidate['source']} p.{candidate['page']}, "
                                f"score {candidate['score']}: {candidate['text']}")
            if row["context_snippets"]:
                line.append("- Context sent to the answer model:")
                for context in row["context_snippets"]:
                    line.append(f"  - {context['source']} p.{context['page']}: {context['text']}")
            line.append("")
    if missing:
        line.extend(["", "### Evidence snippets missing from the index", ""])
        for question_id, snippets in missing.items():
            line.extend(f"- {question_id}: {snippet}" for snippet in snippets)
    line.extend(["", "## Run settings", "",
                 f"- Pipeline: `{metadata['pipeline']}`",
                 f"- Questions: `{metadata['questions_file']}`",
                 f"- Warm-up runs per question: {metadata['warmup_runs_per_question']}",
                 f"- Measured runs per question: {metadata['measured_runs_per_question']}",
                 f"- Python: {metadata['python']}", f"- Platform: {metadata['platform']}", ""])
    return "\n".join(line)


def main():
    parser = argparse.ArgumentParser(description="Measure RAG answer quality, retrieval, and latency.")
    parser.add_argument("--pipeline", type=Path, default=DEFAULT_PIPELINE)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--source", default="", help="default source for questions without one")
    parser.add_argument("--corpus", type=Path, help="isolated folder of unseen PDFs for V2")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmark_output/v2")
    parser.add_argument("--runs", type=int, default=1, help="measured runs per question")
    parser.add_argument("--warmup", type=int, default=0, help="discarded warm-up runs per question")
    parser.add_argument("--failed-from", type=Path, help="Only retry failures in a previous results.json")
    parser.add_argument("--limit", type=int, help="run only the first N questions")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be at least 1 and --warmup must be 0 or more")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    os.chdir(ROOT)
    args.pipeline = args.pipeline if args.pipeline.is_absolute() else ROOT / args.pipeline
    args.questions = args.questions if args.questions.is_absolute() else ROOT / args.questions
    args.out = args.out if args.out.is_absolute() else ROOT / args.out
    if args.failed_from and args.failed_from.resolve().parent == args.out.resolve():
        parser.error("Use a separate --out directory to preserve the original results.")
    try:
        run_benchmark(args)
    except Exception as exc:
        traceback.print_exc()
        args.out.mkdir(parents=True, exist_ok=True)
        error_text = (
            "RAG BENCHMARK — RUN FAILED\n"
            "===========================\n\n"
            f"Status: runtime failure before benchmark completion\n"
            f"Questions configured: {len(json.loads(args.questions.read_text(encoding='utf-8')))}\n"
            "Questions scored: 0 (no complete benchmark result is available)\n"
            f"Pipeline: {args.pipeline}\n"
            f"Questions file: {args.questions}\n\n"
            "Error:\n"
            f"{type(exc).__name__}: {exc}\n\n"
            "This is an infrastructure/model runtime failure, not a RAG answer-quality score. "
            "Resolve the model service issue and run the benchmark again.\n"
        )
        (args.out / "benchmark_results.txt").write_text(error_text, encoding="utf-8")
        (args.out / "benchmark_results.json").write_text(json.dumps({
            "status": "runtime_failure",
            "questions_configured": len(json.loads(args.questions.read_text(encoding="utf-8"))),
            "questions_scored": 0,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "pipeline": str(args.pipeline),
            "questions_file": str(args.questions),
        }, indent=2), encoding="utf-8")
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
