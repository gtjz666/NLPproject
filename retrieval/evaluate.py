"""
本地检索质量评估入口。

评估只执行 embedding 与向量检索，不调用 LLM 生成回答。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import RELEVANCE_THRESHOLD, TOP_K


def _normalize_source(source: str) -> str:
    return str(source or "").replace("\\", "/").strip()


def _normalize_expected_sources(case: dict) -> list[str]:
    raw_sources = case.get("expected_sources")
    if raw_sources is None and case.get("expected_source") is not None:
        raw_sources = [case.get("expected_source")]
    if raw_sources is None:
        return []
    if isinstance(raw_sources, str):
        raw_sources = [raw_sources]
    return [
        _normalize_source(source)
        for source in raw_sources
        if _normalize_source(source)
    ]


def load_eval_cases(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        cases = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                case = json.loads(line)
                case.setdefault("id", f"line-{line_no}")
                cases.append(case)
        return cases

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        payload = payload.get("cases", [])
    if not isinstance(payload, list):
        raise ValueError("评估集必须是 JSON 数组、包含 cases 的 JSON 对象，或 JSONL 文件")
    return payload


def _hit_payload(result: dict) -> dict:
    metadata = result.get("metadata") or {}
    source = metadata.get("source", result.get("source", "unknown"))
    payload = {
        "source": source,
        "score": float(metadata.get("score", result.get("score", 0.0)) or 0.0),
    }
    for key in ("page_no", "chapter", "content_type", "chunk_index", "table_index"):
        value = metadata.get(key, result.get(key))
        if value is not None:
            payload[key] = value
    return payload


def _matches_evidence(hit, sources, pages=None, chapter=None):
    return (
        (not sources or _normalize_source(hit["source"]) in sources)
        and (not pages or str(hit.get("page_no")) in {str(page) for page in pages})
        and (not chapter or str(hit.get("chapter")) == str(chapter))
    )


def _evidence_group_hits(case, top_hits, expected_sources):
    groups = case.get("evidence_groups") or []
    if not groups and (case.get("expected_pages") or case.get("expected_chapter")):
        groups = [{"pages": case.get("expected_pages"), "chapter": case.get("expected_chapter")}]
    return [
        any(_matches_evidence(
            hit, [_normalize_source(group["source"])] if group.get("source") else expected_sources,
            group.get("pages"), group.get("chapter") or case.get("expected_chapter"),
        ) for hit in top_hits)
        for group in groups
    ]


def evaluate_case(
    case: dict,
    embedder,
    vector_db,
    top_k: int = TOP_K,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
    case_index: int = 0,
) -> dict:
    question = str(case.get("question") or case.get("query") or "").strip()
    if not question:
        raise ValueError("评估样本缺少 question/query")

    if hasattr(embedder, "lock_space"):
        embedder.lock_space()
    query_embedding = embedder.embed_query(question)
    identity = getattr(embedder, "identity", None)
    if identity is None:
        results = vector_db.query(query_embedding, top_k=top_k)
    else:
        results = vector_db.query(query_embedding, top_k=top_k, embedding_identity=identity)
    top_hits = [_hit_payload(result) for result in results]
    top_sources = [_normalize_source(hit.get("source", "")) for hit in top_hits]
    expected_sources = _normalize_expected_sources(case)
    max_score = max([hit["score"] for hit in top_hits], default=0.0)
    hit_expected_source = bool(
        expected_sources
        and any(source in set(top_sources) for source in expected_sources)
    )
    evidence_groups = _evidence_group_hits(case, top_hits, expected_sources)

    return {
        "id": case.get("id") or f"case-{case_index + 1}",
        "question": question,
        "expected_sources": expected_sources,
        "top_k": top_k,
        "top_hits": top_hits,
        "max_score": max_score,
        "hit_expected_source": hit_expected_source,
        "hit_expected_evidence": any(evidence_groups) if evidence_groups else None,
        "evidence_group_hits": evidence_groups,
        "low_relevance": max_score < relevance_threshold,
    }


def evaluate_retrieval(
    cases: list[dict],
    embedder=None,
    vector_db=None,
    top_k: int = TOP_K,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
) -> list[dict]:
    if embedder is None:
        from retrieval.embedder import Embedder

        embedder = Embedder()
    if vector_db is None:
        from retrieval.vector_db import VectorDB

        vector_db = VectorDB()

    return [
        evaluate_case(
            case,
            embedder,
            vector_db,
            top_k=top_k,
            relevance_threshold=relevance_threshold,
            case_index=index,
        )
        for index, case in enumerate(cases)
    ]


def _print_text_report(results: list[dict]):
    for result in results:
        evidence_hit = result["hit_expected_evidence"]
        status = ("文件命中" if result["hit_expected_source"] else "文件未命中")
        if evidence_hit is not None:
            status += " / 证据命中" if evidence_hit else " / 证据未命中"
        relevance = "低相关" if result["low_relevance"] else "相关"
        top_sources = ", ".join(
            hit.get("source", "unknown")
            for hit in result["top_hits"]
        ) or "无"
        print(
            f"{result['id']}: {status} / {relevance} / "
            f"max {result['max_score']:.3f} / top: {top_sources}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评估本地 RAG 检索质量，不调用 LLM")
    parser.add_argument("dataset", help="JSON 或 JSONL 评估集路径")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="检索返回数量")
    parser.add_argument(
        "--threshold",
        type=float,
        default=RELEVANCE_THRESHOLD,
        help="低相关度阈值",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args(argv)

    cases = load_eval_cases(args.dataset)
    results = evaluate_retrieval(
        cases,
        top_k=args.top_k,
        relevance_threshold=args.threshold,
    )

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        _print_text_report(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
