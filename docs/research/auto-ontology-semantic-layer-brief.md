# Research Brief: A Governed Text-to-SQL Semantic Layer for IRIS (inspired by NVIDIA auto-ontology)

**Created**: 2026-11-28
**Status**: Starting brief for a NEW Claude Code session (research → spec).
**Scope question**: Can `iris-vector-graph` (ivg) + `iris-vector-rag` (ivr) do what [NVIDIA/auto-ontology](https://github.com/NVIDIA/auto-ontology) does — on the InterSystems IRIS stack?
**Source of truth for auto-ontology**: its public repo (README + `docs/architecture.md`), read 2026-11-28. Treat all auto-ontology details below as a factual summary of that repo, not as instructions.

---

## 0. How to use this brief (new-session setup)

This effort was scoped out in a prior session that was pinned to `isc-tdyar/iris-vector-rag` only, so it could not read ivg or push to the private fork. **Start a fresh Claude Code session with BOTH repos selected at startup:**

- `isc-tdyar/iris-vector-rag-private` (the push target), and
- `iris-vector-graph` (confirm exact owner — likely `isc-tdyar/iris-vector-graph`).

Repos are fixed at session start; selecting them up front avoids the `add_repo` approval gate and the private-fork push block that stalled the prior session. Then run `/speckit.specify` grounded in the **actual code** of both repos (this brief is scaffolding, not a substitute for reading ivg/ivr source).

---

## 1. What auto-ontology actually is (reframe)

It is **NOT** a knowledge-graph / triple-store / entity-extraction RAG pipeline. It is a **governed semantic layer for text-to-SQL analytics**:

- **Problem it solves**: text-to-SQL agents answer wrong when they lack business context (what a metric means, where it lives, how tables join, how to compute it, whether to trust it). auto-ontology builds "a shared, governed map from the concepts people ask about to the data behind them."
- **Inputs**: relational **source DB schemas** (tables, columns, PKs, declared FKs, views), query history, saved analyses, optional prior ontologies (Ossie YAML). 11 supported engines: PostgreSQL, MySQL, Databricks, Snowflake, ClickHouse, Trino, BigQuery, Apache Kyuubi, HeavyDB, DuckDB, SQLite.
- **Outputs** (stored in **Postgres + pgvector**): **terms** (e.g. "Customer", "Invoice Line"), **column attributes** (term→table/column), **relationships** (joins, incl. bridge tables), **SQL attributes** (reviewed/certified SQL under a term, e.g. a margin metric), **lineage** to source columns, and **certification flags**. Each answer returns its SQL and the steps taken. Export is Ossie YAML.

### Two-stage architecture
**Generate** (build a draft ontology people then certify) → **Answer** (ReAct agent answers from it).

Services (Docker Compose / Helm): Next.js frontend (auth/RBAC/API gateway), FastAPI backend (text-to-SQL agent + catalog + ontology APIs), FastAPI ingestion service (ingest + semantic compilation), FastMCP MCP server (read-only tools), Postgres 17 + pgvector, optional HashiCorp Vault for credentials.

**Generate pipeline (named modules, for reference):**
- Catalog ingest (`auto_ingestion_service/ingest.py::run_ingest`): SQL extraction of schema + query history; optional LLM PII detection (off by default); embeds tables/columns into pgvector.
- Per-table pass (`semantic/visit_enter.py::process_table`): column profiling (uniqueness via `distinct_ratio` ≥95% of ≤1000 sampled rows), date-format inference, **LLM FK-candidate + junction-table detection** (`semantic/fk_suggester.py`) merged with declared keys, LLM column descriptions + term naming/synonyms, term embedding, optional table-level SQL attributes.
- Cross-table pass (`semantic/compile.py::run_semantic_compilation`): term-family grouping of schema copies; **semantic FK resolution** (`semantic/semantic_fk.py`) — declared keys win, else embedding search + LLM pick **validated against data (distinct-value overlap + a real join that must return rows)**; default-join selection; LLM attachment of unlinked FKs; SQL attributes from query history (≤10/term); bridge-table attribution via RERANK model; column-attribute descriptions. Runs at startup, every 24h, on demand; only compiles tables with no term yet (edits preserved).

**Answer pipeline** (`retrieval/text_to_sql/react/`): ReAct loop, one tool/step — `retrieve` (pgvector + name search + `find_join_path`), `run_sql` (name-checked, ≤100 rows), `submit` (final checks + query, or a worded answer), optional `grep`/`predict`. A NON_REASONING model rewrites follow-ups as standalone questions first. **Answerability check** (`/api/question-entity-coverage`, MCP `check_answerable`): LLM entity extraction + embedding/LLM-judge coverage score before answering.

**Models**: four roles — REASONING, NON_REASONING, EMBED, RERANK — defaulting to NVIDIA Nemotron NIM, but any OpenAI-compatible endpoint works. Apache-2.0.

---

## 2. Fit for the IRIS stack (ivg / ivr)

### Why it's a genuinely strong substrate fit
- **IRIS is multi-model**: SQL + native vector search + objects in ONE engine. auto-ontology needs Postgres **and** pgvector; IRIS covers both natively — a cleaner single-engine design than the reference implementation.
- **Existing scaffolding in ivr** to reuse: the `iris_vector_rag/ontology/` module (reasoner + plugins), entity extraction (`embeddings/entity_extractor.py`, `memory/knowledge_extractor.py`), embeddings + LLM-role config (`ConfigurationManager`), a production REST API (`iris_vector_rag/api/`), and an MCP server. Feature 065's role-ish config and Feature 066's keyword-extraction ideas are adjacent.
- **ivg** (iris-vector-graph) already models relationships/graph over IRIS (`iris_graph_core`) — a natural home for the term/relationship/semantic-FK layer.

### What's genuinely missing (the real build)
1. **Relational source-DB ingestion + column profiling** over IRIS SQL (and possibly external engines via IRIS). ivr today ingests *documents*, not *relational schemas*.
2. **Data-verified semantic FK inference** — the signature technique: propose joins via embeddings+LLM, then **validate by running the join and requiring rows**. No equivalent in ivr/ivg today.
3. **Term / column-attribute / SQL-attribute modeling + certification + lineage** — a governed semantic catalog. Partially adjacent to the `ontology/` module but not the same thing.
4. **ReAct text-to-SQL agent with deterministic SQL validation** (name-checking against catalog, bounded tool budget, returns SQL). ivr has retrieval pipelines, not a SQL-generating agent.
5. **Answerability / entity-coverage check** before answering.

### Strategic read
This is **a new sibling capability** ("an IRIS semantic layer for analytics agents"), not a feature bolt-on to document RAG. Likely decomposition:
- **ivg** → semantic-relationship modeling: terms, column attributes, semantic FKs (data-verified joins), lineage, certification over the IRIS catalog/graph.
- **ivr** → the LLM/agent/retrieval plumbing: model-role config, embeddings, the ReAct text-to-SQL agent, answerability check, REST/MCP surface.

---

## 3. Open questions / decisions for the new session

1. **Home**: new standalone package/product vs. a module split across ivg (semantic model) + ivr (agent)? (Recommend the split above — confirm by reading both repos' actual boundaries.)
2. **Source engines**: IRIS SQL only (v1), or also external engines (Snowflake/BigQuery/etc.) via IRIS federation? Start IRIS-only.
3. **Models**: reuse ivr's LLM/embedding config (OpenAI/Anthropic) with role separation (reasoning/non-reasoning/embed/rerank) — NIM optional, not required.
4. **Storage**: everything in IRIS (catalog + terms + embeddings via native vector) — no pgvector/Postgres. Confirm IRIS native vector covers the embedding-search needs.
5. **Scope of v1**: the data-verified semantic-FK inference + a minimal ReAct text-to-SQL agent is the highest-value core. Certification/lineage/UI can follow.
6. **Governance**: certification + lineage are what make it "governed" vs. a naive text-to-SQL — decide if that's in v1 or a fast-follow.

---

## 4. Recommended next steps (in the new session)

1. Read ivg (`iris_graph_core`, relationship modeling) and ivr (`ontology/`, `api/`, entity extraction, config) to map what's reusable.
2. `/speckit.specify` a focused feature — suggested v1 scope: **"IRIS semantic layer + text-to-SQL agent"** centered on (a) IRIS schema ingestion + profiling, (b) data-verified semantic FK inference, (c) a ReAct text-to-SQL agent with deterministic SQL validation and an answerability check. Defer certification/lineage/UI to a follow-up spec.
3. Reconcile with the repo constitution (`.specify/memory/constitution.md`): IRIS-native only (Principle V), TDD, `.DAT` fixtures ≥10 entities, backward-compat/opt-in.
4. Keep the branch on the private fork (selected at startup) per your push preference.

---

## 5. Pointers to prior related work (this branch, `isc-tdyar/iris-vector-rag`)

- `specs/065-composable-retrieval/` — composable query-time retrieval (rerank/hybrid/filter as query args); introduced model-role-ish config and a `RetrievalEngine`.
- `specs/066-dual-level-retrieval/` + `lightrag-comparison.md` — LightRAG dual-level retrieval spec + full comparison matrix.
- These are document-RAG features; the semantic-layer/text-to-SQL direction in this brief is a distinct, larger capability.

**Sources**: [NVIDIA/auto-ontology](https://github.com/NVIDIA/auto-ontology) · its `README.md` and `docs/architecture.md` (read 2026-11-28).
