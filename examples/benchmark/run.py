"""Build and evaluate an isolated, author-written benchmark corpus."""

import argparse
from pathlib import Path

from pydantic import TypeAdapter
from qdrant_client import QdrantClient

from enterprise_rag.config import get_settings
from enterprise_rag.evaluation.dataset_builder import EvalSample
from enterprise_rag.evaluation.evaluator import AblationRunner
from enterprise_rag.generation import RAGService
from enterprise_rag.ingestion.chunker import ParentChildChunker
from enterprise_rag.ingestion.parser import EnterpriseDocumentParser
from enterprise_rag.ingestion.pipeline import IngestionPipeline
from enterprise_rag.ingestion.vector_store import QdrantVectorStore
from enterprise_rag.retrieval.hybrid import HybridRetriever


CORPUS = Path(__file__).resolve().parent / "corpus"
QUESTIONS = {
    "sql-window-functions.txt": [
        ("登录次数是 12、12、8 时，用 RANK 排出的名次是什么？", "第 1、1、3 名。", "detail_lookup", "第 1、1、3 名"),
        ("登录时间相同的两条记录，取最近一条时用什么字段确定先后？", "用 event_id 降序打破时间戳并列。", "detail_lookup", "event_id DESC"),
        ("如何用窗口函数取每个用户最后一次登录？", "按 user_id 分区，按 login_time 和 event_id 降序使用 ROW_NUMBER() 编号，在外层保留 rn = 1。", "mechanism", "rn = 1"),
        ("GROUP BY 和窗口函数对输入行数有什么区别？", "GROUP BY 每组聚合为一行，窗口函数保留输入行数。", "concept_comparison", "保留输入的行数"),
    ],
    "sql-joins.txt": [
        ("用户和订单左连接时，没有订单的用户会怎样？", "该用户行仍保留，订单字段为 NULL。", "detail_lookup", "即使某用户没有订单也会保留用户行"),
        ("如果想保留没有已付款订单的用户，付款状态条件应写在哪里？", "写在 LEFT JOIN 的 ON 条件中。写在 WHERE 中会过滤没有匹配订单的用户。", "mechanism", "ON 条件"),
        ("左连接后按用户统计订单，无订单时 COUNT(*) 和 COUNT(order_id) 分别是多少？", "COUNT(*) 为 1，因为会计入占位行。COUNT(order_id) 为 0，因为忽略 NULL。", "concept_comparison", "占位行计为 1"),
        ("LEFT JOIN 和 INNER JOIN 对无订单用户的处理有何差别？", "LEFT JOIN 保留无订单用户，INNER JOIN 只保留匹配到订单的用户。", "concept_comparison", "INNER JOIN 只返回两侧匹配的记录"),
    ],
    "retrieval-evaluation.txt": [
        ("为什么 RRF 融合时不需要直接比较 BM25 与向量检索的分数？", "RRF 用各路排名的倒数加分，融合依据是排名。", "mechanism", "各路排名的倒数"),
        ("多个候选子块来自同一父块时，如何保证三份上下文尽可能对应三个不同父块？", "先按父块去重，再按最终上限取父块。", "mechanism", "先去重再按最终上限取父块"),
        ("来源父块命中率与生成回答的忠实度分别衡量什么？", "前者衡量最终上下文是否包含已标注来源，后者衡量回答陈述是否得到检索上下文支持。", "concept_comparison", "回答中的陈述是否能由检索上下文支持"),
        ("问题里有明确术语和标识符时，哪种检索适合？", "BM25，因为它基于分词后的词项匹配。", "detail_lookup", "明确术语或标识符"),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/eval/demo_corpus"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    settings = get_settings().model_copy(
        update={
            "raw_dir": CORPUS,
            "parsed_dir": output / "parsed",
            "storage_dir": output / "storage",
            "eval_dir": output,
            "qdrant_collection": "demo_benchmark",
        }
    )
    settings.ensure_directories()
    document_parser = EnterpriseDocumentParser(settings=settings)
    chunker = ParentChildChunker(settings=settings)
    docs = [document_parser.parse_file(CORPUS / filename) for filename in QUESTIONS]
    parents, _ = chunker.chunk_documents(docs, persist=False)
    samples = []
    for filename, questions in QUESTIONS.items():
        for question, answer, category, evidence in questions:
            source, = (
                parent for parent in parents
                if parent.filename == filename and evidence in parent.content
            )
            samples.append(
                EvalSample(
                    sample_id=f"demo_{len(samples) + 1:03d}",
                    question=question,
                    ground_truth=answer,
                    category=category,
                    filename=filename,
                    source_parent_id=source.parent_id,
                )
            )
    (output / "eval_dataset.json").write_bytes(
        TypeAdapter(list[EvalSample]).dump_json(samples, indent=2)
    )
    print(f"Validated {len(samples)} questions across {len(docs)} documents.", flush=True)
    if args.validate_only:
        return

    vectors = QdrantVectorStore(settings=settings, client=QdrantClient(":memory:"))
    pipeline = IngestionPipeline(
        settings=settings, parser=document_parser, chunker=chunker, vector_store=vectors
    )
    pipeline.ingest_directory(CORPUS, replace_existing=False)
    retriever = HybridRetriever(
        settings=settings,
        vector_store=vectors,
        bm25_index=pipeline.bm25_index,
        parent_store=pipeline.parent_store,
        embedder=pipeline.embedder,
    )
    service = RAGService(settings=settings, retriever=retriever)
    runner = AblationRunner(settings=settings, rag_service=service)
    print(runner.run(samples, top_k=3).to_markdown())


if __name__ == "__main__":
    main()
