# Feature Specification: IRIS Semantic Layer + Text-to-SQL Agent

**Feature Branch**: `claude/auto-ontology-semantic-layer-d70ayb` (spec number 094; no separate `094-*` branch is created)
**Created**: 2026-11-28
**Status**: Draft
**Input**: User description: "IRIS semantic layer + text-to-SQL agent (inspired by NVIDIA auto-ontology): whole-schema ingestion and profiling, data-verified semantic FK inference, and a minimal ReAct text-to-SQL agent with deterministic SQL validation and an answerability check. IRIS-only; no Postgres/pgvector. Research basis: `docs/research/auto-ontology-semantic-layer-brief.md`."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Build a catalog from an IRIS schema (Priority: P1)

A data owner points the system at one or more IRIS SQL schemas. The system reads every table and column, records declared keys, profiles each column (how unique its values are, what date formats it holds, how many nulls), and produces a plain-language description and a business term for each table and column. The result is a searchable catalog that a person can inspect and that later stories build on.

**Why this priority**: Everything else depends on a trustworthy map of what data exists. On its own it already lets a person search "where does customer revenue live?" and get tables and columns back.

**Independent Test**: Run ingestion against a fixture schema of at least 10 tables. Verify every table and column appears in the catalog with profile statistics, that declared keys are recorded, and that a concept search returns the expected tables.

**Acceptance Scenarios**:

1. **Given** a schema with tables, columns, primary keys and declared foreign keys, **When** ingestion runs, **Then** the catalog contains every table and column with its type, nullability, declared keys, and profile statistics.
2. **Given** a column whose sampled values are at least 95% distinct, **When** profiling runs, **Then** the column is flagged as uniquely identifying.
3. **Given** a text column holding dates in a consistent non-ISO format, **When** profiling runs, **Then** the detected format is recorded.
4. **Given** a catalog already built, **When** ingestion runs again after one table gains a column, **Then** only the changed table is refreshed and human edits to other entries are preserved.
5. **Given** a vector column in the source schema, **When** ingestion runs, **Then** it is recorded as a vector column, not misreported as text.

---

### User Story 2 - Find joins the schema never declared (Priority: P1)

Real schemas often lack declared foreign keys. The system proposes likely joins between tables (using name and meaning similarity plus a language model), then **verifies each proposal against the data**: the two columns must share values, and a real join between them must return rows. Only verified joins enter the catalog. Where a foreign key is already declared, the declared key always wins.

**Why this priority**: This is the core differentiator. Unverified, model-guessed joins are the main source of wrong analytics answers.

**Independent Test**: Use a fixture schema in which some joins are declared, some are undeclared but real, and some are plausible-looking but false. Verify declared joins are kept, undeclared real joins are found and marked as verified, and false joins are rejected with a recorded reason.

**Acceptance Scenarios**:

1. **Given** two tables joined by a declared foreign key, **When** join inference runs, **Then** the declared join is recorded as authoritative and no model proposal overrides it.
2. **Given** an undeclared but real relationship, **When** inference runs, **Then** a join is recorded with its supporting evidence (value overlap and the row count returned by a test join).
3. **Given** a proposed join whose columns share no values or whose test join returns no rows, **When** inference runs, **Then** the proposal is rejected and the rejection reason is stored.
4. **Given** a junction (bridge) table between two entities, **When** inference runs, **Then** the many-to-many path through it is recorded.
5. **Given** the language model is unavailable, **When** inference runs, **Then** declared joins and deterministic matches (exact name and type) are still produced and the run reports degraded mode.

---

### User Story 3 - Ask a question in plain language and get SQL plus an answer (Priority: P1)

A user asks a business question. The system first decides whether the catalog can answer it. If it can, an agent works in short steps (look up relevant tables and joins, run a read-only query, then submit a final answer) and returns the answer together with the exact SQL and the steps taken. Every query is checked before it runs: only read-only statements are allowed, every table and column named must exist in the catalog, and results are capped at 100 rows. The agent has a fixed step budget and stops with an honest "could not answer" when it runs out.

**Why this priority**: This is the user-visible payoff. It is placed alongside P1 stories because it is only valuable once US1 and US2 exist, but it is the reason they exist.

**Independent Test**: With a prebuilt catalog over a fixture schema, ask a set of questions with known answers (including multi-table questions needing an inferred join). Verify correct answers, returned SQL, and that unsafe or invalid SQL is rejected without touching the data.

**Acceptance Scenarios**:

1. **Given** a catalog and a question answerable from it, **When** the user asks, **Then** the system returns an answer, the SQL used, and the ordered steps taken.
2. **Given** a question that needs a join the schema never declared, **When** the agent runs, **Then** it uses the verified inferred join.
3. **Given** the agent proposes SQL referencing a table or column not in the catalog, **When** validation runs, **Then** the query is rejected before execution and the agent is told which name is unknown.
4. **Given** the agent proposes SQL that modifies data or schema, **When** validation runs, **Then** it is rejected and never executed.
5. **Given** a query that would return more than 100 rows, **When** it runs, **Then** at most 100 rows are returned and the response states the result was truncated.
6. **Given** a question about concepts absent from the catalog, **When** the answerability check runs, **Then** the system declines with the missing concepts named, without running any query.
7. **Given** the agent exhausts its step budget, **When** the budget is reached, **Then** it returns a clear "could not answer" result with the steps taken, not a guess.
8. **Given** a follow-up question that depends on the previous turn, **When** the user asks it, **Then** it is rewritten as a standalone question before answering.

---

### User Story 4 - Use the semantic layer from agent tools (Priority: P2)

An external AI assistant connects through the existing tool-server interface and can search the catalog, check whether a question is answerable, find a join path between two tables, and ask a question. These tools are read-only.

**Why this priority**: Extends reach to other agents, but the core value is already delivered by US1–US3.

**Independent Test**: Start the tool server against a built catalog; call each tool and verify results and that no tool can change source data or the catalog.

**Acceptance Scenarios**:

1. **Given** a built catalog, **When** a client lists tools, **Then** catalog search, answerability check, join-path lookup, and ask-question are present.
2. **Given** a client calls the answerability check, **When** the question is outside the catalog, **Then** it receives a not-answerable result with reasons.

---

### Edge Cases

- A table has zero rows: profiling records that fact; join verification cannot pass for joins involving it and records "no data to verify".
- Very large tables: profiling samples (at most 1,000 rows per column) instead of scanning everything.
- Composite keys: single-column join inference is in scope; composite joins are recorded only if declared.
- Two columns with the same name but unrelated meaning (e.g., `id` in every table): same-name alone never verifies a join; data evidence is required.
- Case or whitespace differences between key values: reported as partial overlap, not silently treated as a match.
- Source schema changes between ingestion and query: queries naming dropped columns fail validation with a "catalog is stale" hint.
- Permission denied on a table: the table is skipped, listed in the ingestion report, and never exposed to the agent.
- Sensitive data: sampled values must not be sent to a language model unless the operator has enabled it; by default only names, types, and statistics are sent.
- Concurrent ingestion runs on the same schema: the second waits or is refused with a clear message.
- Ambiguous natural-language question matching several terms: the agent asks for clarification or states the interpretation it chose.

## Requirements *(mandatory)*

### Functional Requirements

**Ingestion and profiling**

- **FR-001**: The system MUST ingest all tables, views, columns, primary keys and declared foreign keys of one or more named IRIS schemas in a single run.
- **FR-002**: The system MUST record, per column, a profile containing at least: null fraction, distinct ratio over a bounded sample (default up to 1,000 rows), and whether it is flagged unique (distinct ratio of 95% or more).
- **FR-003**: The system MUST infer and record date formats for columns that hold dates as text.
- **FR-004**: The system MUST correctly identify vector columns, relying on a functional check rather than the driver-reported type.
- **FR-005**: The system MUST generate for each table and column a plain-language description and a business term with synonyms, and make them searchable by meaning.
- **FR-006**: The system MUST be re-runnable: unchanged tables are not reprocessed, changed tables are refreshed, and human edits to existing catalog entries are never overwritten.
- **FR-007**: The system MUST NOT send sampled column values to a language model by default; sending values MUST be an explicit operator opt-in.
- **FR-008**: The system MUST produce an ingestion report listing tables processed, skipped (with reason), and any degraded steps.

**Semantic joins**

- **FR-009**: The system MUST treat declared foreign keys as authoritative; inferred joins MUST NOT override them.
- **FR-010**: The system MUST propose candidate joins for undeclared relationships using meaning-based matching and a language model.
- **FR-011**: The system MUST accept a candidate join only if both checks pass: the two columns share distinct values, and an actual join between them returns at least one row.
- **FR-012**: The system MUST store, for each accepted join, its evidence (overlap measure and test-join row count) and, for each rejected candidate, the reason.
- **FR-013**: The system MUST detect junction tables and record many-to-many paths.
- **FR-014**: The system MUST provide a join-path lookup between any two catalog tables, returning the shortest verified path or stating none exists.
- **FR-015**: When no language model is available, the system MUST still produce declared and exact-match joins and MUST report degraded mode.

**Question answering**

- **FR-016**: The system MUST run an answerability check before answering and decline, naming the missing concepts, when the catalog does not cover the question.
- **FR-017**: The agent MUST work in discrete steps with exactly these actions: retrieve catalog context, run a query, and submit a final result.
- **FR-018**: The agent MUST have a configurable maximum step budget and MUST end with an explicit "could not answer" outcome when it is exhausted.
- **FR-019**: Before any query executes, the system MUST validate it deterministically: only a single read-only SELECT statement is allowed; every table and column MUST exist in the catalog; row limiting MUST use IRIS syntax (`SELECT TOP n`).
- **FR-020**: Query results MUST be capped at 100 rows, with truncation stated in the response.
- **FR-021**: Every answer MUST return the SQL executed and the ordered steps taken.
- **FR-022**: Rejected queries MUST produce a specific, actionable error back to the agent and MUST NOT reach the data.
- **FR-023**: The system MUST rewrite context-dependent follow-up questions into standalone questions before answering.
- **FR-024**: The agent MUST execute queries with read-only privileges, independent of the application-level validation.

**Platform**

- **FR-025**: All catalog, term, join, and embedding data MUST be stored in IRIS using its native vector support, with no external relational or vector database.
- **FR-026**: Language models MUST be configurable by role (at least a reasoning role, a lightweight rewriting role, and an embedding role), reusing the existing configuration and ConfigStore-based model resolution; API keys MUST never appear in logs or errors.
- **FR-027**: The capabilities MUST be exposed through the existing tool-server interface as read-only tools (catalog search, answerability check, join path, ask question).
- **FR-028**: The feature MUST be opt-in and MUST NOT change behavior of existing pipelines.
- **FR-029**: All integration tests MUST run against a live IRIS using the project container, with fixture data of at least 10 tables.

### Key Entities

- **Source Schema**: a named IRIS schema registered for ingestion, with its last-ingested time and report.
- **Table Entry / Column Entry**: catalog records for each source table and column, holding type, keys, profile statistics, description, and embedding.
- **Term**: a business concept (e.g., "Customer") with synonyms, linked to one or more table entries; human-editable.
- **Semantic Join**: a relationship between two columns, with origin (declared or inferred), verification status, evidence, and rejection reason where applicable.
- **Join Path**: an ordered chain of Semantic Joins between two tables, including junction tables.
- **Answer Run**: one question with its answerability verdict, steps, SQL, result summary, and outcome (answered, declined, budget exhausted, error).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: On the fixture schema, 100% of declared keys are captured and 100% of tables and columns appear in the catalog after one ingestion run.
- **SC-002**: On a fixture with seeded undeclared joins, at least 90% of true joins are found and verified, and 0 false joins (seeded decoys) are accepted.
- **SC-003**: 0% of unsafe statements (any write, DDL, multi-statement, or unknown name) in the test corpus ever execute.
- **SC-004**: On a fixture question set of at least 20 questions with known answers (including at least 5 requiring an inferred join), at least 80% are answered correctly.
- **SC-005**: 100% of out-of-catalog questions in the test set are declined with the missing concepts named and without running any query.
- **SC-006**: Every returned answer includes SQL and steps; no response exceeds 100 result rows.
- **SC-007**: Re-running ingestion on an unchanged 10-table schema reprocesses 0 tables and preserves 100% of human edits.
- **SC-008**: A user obtains an answer to a typical question in under 30 seconds with the default configuration.
- **SC-009**: With the language model disabled, ingestion still completes and reports degraded mode, with no crash.

## Assumptions

- **Source scope**: IRIS SQL schemas on the same IRIS instance only. External engines are out of scope for v1.
- **Home of the feature**: v1 lives in this repository and stores its data in IRIS tables owned by it. Whether terms and semantic joins should later move into, or sync with, the separate iris-vector-graph project is deferred; no dependency between the two projects exists today and v1 does not create one. This is recorded as an open decision for the planning phase.
- **Reuse over rebuild**: the existing single-table catalog reader, SQL executor, configuration manager, ConfigStore-based model resolution, vector store, retrieval engine, and tool-server skeleton are extended rather than replaced. There is no existing agent loop, ontology package, or REST API in this repository, so those are new.
- **Models**: the same model endpoints already supported by the project are used; no specific vendor is required. Embedding dimension defaults follow the project default.
- **Single user, single tenant**: no multi-user permissions or approval workflow in v1.
- **Read-only access**: the agent connects with a read-only database account provided by the operator.
- **Out of scope for v1**: certification of answers or SQL, lineage tracking, any UI, mining of query history, export to external ontology formats, composite-key join inference.

## Dependencies

- A running IRIS instance (project container) with at least one populated schema.
- At least one configured language model and one embedding model for full functionality.
- Constitution constraints: live-IRIS tests, test-first, fixture data, explicit backend mode, early config validation.
