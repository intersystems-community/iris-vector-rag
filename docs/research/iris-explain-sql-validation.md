# Research: IRIS `EXPLAIN` as a pre-execution SQL check (spec 094, grilling Q4)

**Created**: 2026-11-28. Sources: InterSystems SQL Reference `RSQL_EXPLAIN` and
"Interpreting an SQL Query Plan" (`GSOE_interpret`) on docs.intersystems.com, plus this
repo's `maxsim_indb.py`. **Not yet verified against a live IRIS** (no container in the
research session) — every "inferred" item below needs an integration test first.

## What the docs state

- Syntax: `EXPLAIN [ALT | ALL] [STAT | STATS] [INTO :host-var] query`. Plain `EXPLAIN`
  returns one row, one column `Plan`, holding an XML string (`<plans><plan><sql/><cost/>`).
- Accepted statements: "The query must be a SELECT, DELETE, or UPDATE query. Specifying an
  INSERT query results in an SQLCODE -481; using EXPLAIN with any other keyword results in
  an SQLCODE -51."
- `STAT` collects runtime statistics (so it runs the query). Never use it for validation.
- Privilege: "you must have execute privileges on the query."
- Plan parts: statement text, query plan, warnings, info. No structured table/column
  attributes are documented; tables and indexes appear in plan text and warnings.
- Cost is relative and "not useful for comparing two different queries".

## What the docs do not state (inferred or unknown)

- That plain EXPLAIN does not execute the query: only implied ("you do not have to
  actually execute the query to generate an execution plan").
- Whether unknown tables/columns, syntax errors and privilege errors are raised at
  EXPLAIN time. Likely, since planning needs the names resolved; must be tested.
- Behaviour with multiple statements, subqueries, CTEs, `%`-functions.
- Whether DDL/CALL reliably give -51 (inferred from the "any other keyword" wording).

## Repo precedent

`iris_vector_rag/pipelines/colbert_iris/maxsim_indb.py:128-137` already runs
`cur.execute(f"EXPLAIN {sql}")` over DB-API. Its note: DB-API refuses parameter values
for EXPLAIN ("Incorrect number of parameters"), so the statement goes in with `?` unbound.

## Consequences for Q4

1. EXPLAIN is a good **second** layer, not the only one. It can give a real engine
   verdict on "does this parse and do all names resolve" without a hand-written parser
   covering IRIS dialect, and it never touches data.
2. It cannot enforce read-only by itself: it accepts UPDATE and DELETE, and "-51 for
   everything else" is inferred. A cheap first-token check (single statement, starts with
   `SELECT`) must run before EXPLAIN, and a read-only DB account backs both (FR-024).
3. It cannot enforce "names exist in *our catalog*" (FR-019): the engine knows the
   schema, not which tables were ingested or certified. Table/column allow-listing against
   the catalog stays our job. Extracting referenced tables from the plan means parsing
   plan text, which is fragile; prefer a small tokenizer that pulls identifiers.
4. It cannot enforce the row cap: apply `SELECT TOP 100` by rewriting the statement.
5. Net design: statement-shape check (cheap, ours) -> identifier allow-list against the
   catalog (ours) -> `EXPLAIN` (engine verdict + error text fed back to the agent) ->
   execute under a read-only account with the TOP cap.

## To verify on a live IRIS before relying on this

Unknown table/column error timing; `EXPLAIN` of `SELECT ...; DROP ...`; of INSERT/DDL/CALL;
subquery/CTE/`%`-function acceptance; returned shape through the Python DB-API wrapper; a
user lacking SELECT privilege on a table.
