# 企业知识库 RAG

这个项目将文档转换为可检索的父子块，并通过 FastAPI 提供带来源引用的中文问答。Docling 负责文档解析，Qdrant 存储子块向量，SQLite 保存父块，jieba 和 BM25 提供关键词召回。混合检索使用 RRF，精排路径使用 Cross-Encoder。RAGAS 评测比较 BM25、Dense、Hybrid 和 Hybrid + Rerank。

## 本地启动

需要 Python 3.12、uv 和 Docker Compose。在项目根目录运行以下命令。

```powershell
uv sync --locked --extra dev
docker compose up -d qdrant
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在 `.env` 中填写 Embedding、重排和生成模型的配置，再把本次要索引的文档放入 `data/raw`。默认配置下，Embedding 和重排走 SiliconFlow，生成与 RAGAS 裁判走 DeepSeek。入库时子块会发给 Embedding 服务，问答时子块和父块分别可能发给重排和生成服务。请先确认原始文档可以发送至所配置的服务。

```powershell
uv run python -m enterprise_rag.ingestion.pipeline
uv run uvicorn enterprise_rag.api.app:app --reload --port 8001
```

另开一个 PowerShell 终端查看服务状态和中文回答。

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
$result = .\examples\query.ps1 -Question 'XGBoost 和 GBDT 有什么区别？'
$result.answer
$result.citations | Format-List
```

`query.ps1` 将请求体编码为 UTF-8 字节并按 UTF-8 解码响应。可以通过 `-Strategy` 和 `-TopK` 更改检索策略和上下文数。FastAPI 自带的 Swagger 界面位于服务的 `/docs`，流式问答接口为 `POST /query/stream`。

## 测试与评测

```powershell
uv run pytest -q
uv run python examples/benchmark/run.py --validate-only
uv run python examples/benchmark/run.py
```

独立基准使用 3 份自写样例文档和 12 道逐题编写的题目，覆盖细节查找、概念对比和机制解释。验证命令离线确认每题的证据可定位到唯一父块。完整命令使用进程内 Qdrant 和独立的 SQLite、BM25 目录，以 `top_k=3` 跑四路 RAGAS。题集和报告写入 `data/eval/demo_corpus`。

原 PDF 的 4 题评测产物位于 `data/eval`。在确认可以发送原语料的环境中，运行以下命令，使用原题集并将新报告写入独立目录。

```powershell
uv run python -m enterprise_rag.evaluation.evaluator --num-samples 4 --top-k 3 --output-dir data/eval/pdf_rerun
```

## 演示与简历描述

演示可先查看 `/health` 中的父块与索引数量，再走一遍中文问答和引用回溯，最后展示四策略的评测指标。故障排查案例可以讲 `eval_004`，在重排结果中正确子块排第 4，但前两个子块来自同一个父块。先去重再取 3 个父块，正确来源进入第 3 个上下文。原 PDF 同一组 4 题复评中，Hybrid + Rerank 的 RAGAS Context Recall 从 0.75 升到 1.00，标注来源命中由 3/4 升到 4/4。纯 Hybrid 的两项结果分别维持在 0.75 和 3/4。

> 构建企业知识库 RAG 后端，实现 Docling 解析、父子切块、Qdrant 与中文 BM25 双路召回、RRF 融合和 Cross-Encoder 重排，通过 FastAPI 提供带引用的问答。实现四策略 RAGAS 对照评测，修复重排后重复子块挤占上下文的问题，在同一份 PDF 的 4 题回归集上将重排策略的 Context Recall 从 0.75 提升至 1.00。
