# Incident Triage Agent

Retrieval-augmented triage of production incidents, kept small enough to read end to end and measured instead of asserted.

Given a new incident, it finds similar past incidents and the right troubleshooting guide, predicts the root cause and the owning team, detects repeats of earlier incidents, and proposes a fix for an engineer to approve. An LLM agent (Semantic Kernel) can do the same through tools, behind access control, guardrails, an optional reviewer agent and an approval gate.

> **What this is and is not.** A personal learning project on synthetic data. Every incident, service name and log line is invented by `triage/data_gen.py` from a fixed seed. Nothing here comes from any employer's code, data or systems. The numbers describe this synthetic benchmark and nothing else.

**New to the ideas?** [`docs/CONCEPTS.md`](docs/CONCEPTS.md) explains every concept used here from the basics, including tokens, prompting, fine-tuning against retrieval, embeddings, chunking, agents and evaluation. [`docs/DESIGN_NOTES.md`](docs/DESIGN_NOTES.md) explains how each part is built. Every module starts with a plain-language description of what it does and why.

**How it was built.** With an AI coding assistant, in December 2026. [`AGENTS.md`](AGENTS.md) holds the commands and rules for anyone, person or agent, who changes the code, and [`docs/PRD.md`](docs/PRD.md) lists the requirements with the tests that check each one.

## What is covered

| Concept | Code | Measured in |
|---|---|---|
| Lexical, latent-semantic and fused retrieval (BM25, TF-IDF, LSA, reciprocal rank fusion) | `triage/retrieval.py` | Experiments 1, 2 |
| Owner routing and recurrence detection on top of retrieval | `triage/routing.py` | Experiments 3, 4 |
| Two-stage retrieval with a learned re-ranker | `triage/rerank.py` | Experiment 5 |
| Graph retrieval: personalized PageRank over an incident knowledge graph | `triage/graph.py` | Experiment 6 |
| Approximate vector search with an inverted-file index | `triage/ann.py` | Experiments 7, 13 |
| Abstention below a confidence floor | `triage/guardrails.py`, `triage/offline.py` | Experiment 8 |
| Role-based access control and permission-trimmed retrieval | `triage/access.py`, `triage/store.py` | Experiment 9 |
| Guardrails: secret redaction, prompt-injection screening, schema and grounding checks, approval gate | `triage/guardrails.py`, `triage/filters.py`, `triage/agent.py` | Experiment 10, tests |
| Chunking long documents and filling a limited context | `triage/chunking.py` | Experiment 11 |
| Knowledge in an index against knowledge in weights; write-back as long-term memory | `triage/knowledge.py` | Experiment 12 |
| Pre-trained embeddings, embedding cache, cross-encoder interface | `triage/embeddings.py`, `triage/experiments_dense.py` | Experiment 13 (static model only) |
| LLM agent with tools, tool-call filter and audit log (Semantic Kernel) | `triage/agent.py`, `triage/plugins.py`, `triage/filters.py` | Tests without a model, at two levels; no live-model results |
| A second agent that reviews the first (multi-agent) | `triage/review.py` | Tests without a model, at two levels; no live-model results |
| LLM as judge for faithfulness, checked against model-free tests | `triage/judge.py` | Tests without a model, at two levels; no live-model results |
| Testing code that calls a model: a scripted model, a stand-in for the API, a local server | `tests/fakes.py`, `tests/test_real_connector.py`, `tests/test_embeddings.py` | The tests themselves |
| Token, cost and latency tracing | `triage/tracing.py` | `triage --trace`, `bench`; agent usage in `eval-agent` |
| Versioned prompts and an agent evaluation harness | `triage/prompts.py`, `triage/evaluate_agent.py` | Harness only; no results shipped |
| Context files for a coding agent: an instruction file, and requirements that each name their tests | `AGENTS.md`, `docs/PRD.md` | `tests/test_context_files.py` holds them to the code; no agent was measured with and without them |
| A demo page that only draws: the report, its evidence and the access rules on one screen | `app.py`, `triage/demo.py` | Tests compare it with the command line and drive the page without a browser; it calls no model |

## Results

480 past incidents, 15 guides, 360 new incidents split into a dev half and an eval half. Every choice (method, threshold, rule, weights) is made on dev; every number below is measured on the 180 eval incidents. Full tables with confidence intervals are in [`results/RESULTS.md`](results/RESULTS.md).

<!-- results:start -->
| # | Question | Measured on the eval half |
|---|---|---|
| 1 | Which retriever? | hit@1 on past incidents: TF-IDF 92.2%, BM25 88.3%, LSA 77.8%, equal-weight rank fusion of BM25 and LSA 81.1%. |
| 2 | What goes in the query? | Right guide at rank 1: 26.1% from the title alone, 80.6% with summary and log lines added. Past incidents: 57.8% to 92.2%. |
| 3 | Who owns it? | Owner accuracy: 47.2% from the service's owning team, 65.6% by voting among 5 similar incidents, 96.7% by predicting the cause first and applying the routing rule. |
| 4 | Is it a repeat? | Similarity threshold: F1 0.06. Shared rare identifier on the same service: precision 95.1%, recall 82.9%, F1 0.89. |
| 5 | Does re-ranking help? | hit@1 92.2% with tfidf alone, 95.0% with a learned second stage (fixed 9, broke 4, sign test p = 0.27). |
| 6 | Does a graph help? | Root-cause accuracy 95.6% by voting among 5 neighbours, 96.7% with personalized PageRank over the incident graph (fixed 4, broke 2, sign test p = 0.69); 45.6% from the graph without text search. |
| 7 | What does approximate search lose? | Probing 1 of 16 clusters compares 7.0% of the vectors and finds 68.1% of the true top 5; probing 4 compares 28.5% and finds 88.1%. |
| 8 | When should it stay silent? | Answering always: 95.6% correct, 8 wrong. Answering only when 3 of 5 neighbours agree: 98.7% correct on 85.0% of incidents, 2 wrong. |
| 9 | What does access control cost? | A user outside the identity team: 92.4% hit@1 on incidents they may see (full access 91.1%), 0.0% on the 23 whose cause is restricted, 0 restricted documents in 1800 results. Filtering after ranking instead leaves 1.5 of 10 results on those 23. |
| 10 | Does the injection screen hold? | Flags 0 of 4837 benign text fields, catches 10 of 10 known attack phrasings and 0 of 15 reworded ones. |
| 11 | How should long documents be cut? | Complete fix inside a 120-word context: whole handbook 17.2%; fixed windows from 16.7% (25 words) to 76.7% (100 words); cut at headings 82.2%. Matching one section finds 35.6%; returning that section's whole guide, 77.2%. |
| 12 | Knowledge in an index or in weights? | Same knowledge: vote 95.6%, trained classifier 96.1%. After 180 more resolved incidents: 99.4% by appending them to the index, 100.0% by retraining, 96.1% without. A new kind of incident after 3 resolved examples: nearest neighbour 83.9%, vote 68.9%, retrained classifier 72.8%, classifier not retrained 0.0%. |
<!-- results:end -->

The table is generated by `python -m triage.cli experiments`; a test fails if it differs from `results/results.json`.

### Experiment 13: a pre-trained embedding model

Run separately because it needs an optional package (`pip install -r requirements-embeddings.txt`). Full tables are in [`results/EMBEDDINGS.md`](results/EMBEDDINGS.md).

<!-- embeddings:start -->
Model: `wordllama-l2-supercat-256`, 256 dimensions. Comparisons in brackets are against TF-IDF on the same incidents.

| Question | Measured on the eval half |
|---|---|
| Does it beat TF-IDF? | hit@1 on past incidents: embeddings 81.1%, TF-IDF 92.2% (fixed 4, broke 24, sign test p < 0.01). Guides: 80.0% against 80.6% (fixed 18, broke 19, sign test p = 1.00). |
| Does it help on thin queries? | Title only, right guide at rank 1: embeddings 17.2%, TF-IDF 30.0% (fixed 17, broke 40, sign test p < 0.01). Past incidents: 40.0% against 57.8% (fixed 4, broke 36, sign test p < 0.01). |
| Does fusing lexical and dense help? | Rank fusion of TF-IDF and embeddings: 83.3% on past incidents (fixed 4, broke 20, sign test p < 0.01), 82.8% on guides (fixed 11, broke 7, sign test p = 0.48). |
| Can dense similarity find repeats? | The nearest past incident is the one being repeated for 6 of 70 repeats (TF-IDF: 12). |
| Does approximate search lose neighbours here too? | Probing 1 of 16 clusters compares 6.8% of the vectors and finds 64.0% of the true top 5. |
<!-- embeddings:end -->

This table is generated by `python -m triage.cli embed-experiments`. The model that was run is a static one: it has one fixed vector per token and averages them. Transformer encoders and API embedding models plug into the same interface (`--backend fastembed`, `--backend openai`) but have not been run here, so nothing above says how they would do. A run with another model writes result files named after that model and leaves this table alone, so the table and the paragraphs about it always describe the same run.

The baseline in this table is TF-IDF for both corpora. Experiment 2 ranks guides with the method chosen on dev (rank fusion of BM25 and LSA), so its title-only figure for guides is not the TF-IDF figure here.

### Reading the results

One incident is about half a point, so small differences are noise. Where two methods are compared on the same incidents, the table gives how many incidents one fixed and broke relative to the other, with an exact sign test.

1. **Measure each ranker before fusing them.** Both lexical methods beat LSA, and equal-weight rank fusion of BM25 with LSA lands below BM25 alone, because fusion gives the weaker ranker the same vote as the stronger one. Experiment 13 repeats the pattern with a pre-trained model: fusing it with TF-IDF is worse than TF-IDF alone on past incidents.
2. **The query matters more than the ranker.** Building the query from title, summary and log lines instead of the alert title moves the right guide to rank 1 about three times as often. No change of ranking method moves anything that much.
3. **Predict the cause, then route.** Some causes always go to one team; others go to whoever owns the affected service. Voting on the owner of similar incidents mixes the two; predicting the cause and applying the routing rule keeps them apart. The rule is the one the generator used, so this shows the value of structure when the rule is known, not that the rule can be learned.
4. **Similar is not the same.** A similarity threshold cannot find repeats: the nearest neighbour of a new incident is usually a different incident of the same kind. That holds for TF-IDF, LSA and the pre-trained embeddings alike. A rare identifier shared with a past incident on the same service can. Its recall is bounded by how often reports name the identifier, which is a setting of the generator.
5. **Re-ranking and the graph score higher, but the gain is not established.** The sign tests say both differences are within what chance produces on 180 incidents. The default pipeline therefore stays TF-IDF plus a vote. The graph is kept for what it adds without dispute, readable evidence paths (`--explain`); on its own, without text search, it is right less than half the time.
6. **Approximate search loses neighbours silently.** Probing one of 16 clusters returns about two thirds of the true top 5, and nothing in the result says so. Recall comes back as more clusters are probed. Recall against exact search is the number to watch; `results/RESULTS.md` explains why the task metric is misleading here.
7. **Staying silent removes most wrong answers.** Requiring 3 of the 5 nearest incidents to agree removes most wrong answers and leaves about one incident in seven unanswered. Most of the held-back answers would have been right; that is the price.
8. **Filter permissions before ranking, not after.** An index built from only what the user may see returns a full page with nothing restricted in it. Filtering after ranking leaves the same user with fewer than 2 of 10 results on the incidents that matter, none at all on about half of them, and a predicted cause decided by documents they may not see. Trimming has a cost of its own: on incidents whose cause is restricted the trimmed user cannot get a right answer, and for about a quarter of those the wrong one clears the confidence floor. The report therefore says when part of the knowledge base was not searched.
9. **Pattern-based injection screening is a tripwire.** It flags none of the dataset's own text and catches every phrasing it was written for. It catches none of the reworded, translated, encoded or split variants. That is why the design does not depend on it: the agent has no tool that changes anything, searches only what its user may see, has its citations checked against the knowledge base, and cannot approve its own fix.
10. **Cut documents where their structure cuts them.** With the guides glued into long handbooks, sending a whole handbook and using tiny windows both fail most of the time, and cutting at headings is best. The piece that matches an incident is usually not the piece that holds the fix: a matched section alone does poorly, and returning its whole guide more than doubles the result. Half-overlapping windows did not help at an equal word budget when the window fits the budget. The guides are close to 100 words each, so 100-word windows do well here by luck.
11. **An index learns by appending; weights learn by training.** A classifier trained on the past incidents and a vote over an index of them score the same within chance. When resolved incidents arrive, the index takes them in by an append and the classifier only by a training run; left alone, the classifier does not improve. Faced with a kind of incident it never saw, a classifier that is not retrained cannot name it at all, while a nearest-neighbour lookup recognises it from a single example more than half the time. With ten examples the approaches are level. The classifier is a stand-in for knowledge held in weights. It is not a fine-tuned language model.
12. **A pre-trained embedding model did not beat TF-IDF here.** The static model that was run is clearly behind TF-IDF on past incidents, level with it on guides, and behind on thin queries. One likely reason is that incident text is full of identifiers, which an embedding model cuts into small pieces. This is one static model on one synthetic dataset, not a verdict on embeddings.

### Retrieval problems and what was done about them

| Problem | How it shows up here | What was done | Experiment |
|---|---|---|---|
| Thin queries | Alert titles alone rarely retrieve the right guide | Build the query from title, summary and log lines | 2 |
| Vectors blur exact identifiers | Both dense methods rank below TF-IDF on past incidents and cannot tell two incidents of the same kind apart | Keep a lexical index; tokenise identifiers as one token; match rare identifiers exactly | 1, 4, 13 |
| Fusing with a weak ranker | On past incidents, rank fusion scores below its better half | Choose the method per corpus on dev; learn weights instead of assuming them equal | 1, 5, 13 |
| "Similar" taken for "the same" | A similarity threshold flags lookalikes as repeats | Structured match: rare shared identifier on the same service | 4 |
| Approximate index misses neighbours | Few probed clusters, low recall, no warning | Raise the number of probed clusters; track recall against exact search | 7, 13 |
| Document too long for the context | A whole handbook does not fit, and what is cut off is arbitrary | Chunk it, and cut at headings | 11 |
| The chunk that matches is not the chunk that answers | A matched section rarely contains the fix | Match on the small piece, return its parent | 11 |
| Confident wrong answers | A wrong top answer reads like a right one | Abstain when the neighbours disagree; show evidence, propose nothing | 8 |
| Permission filter in the wrong place | Filtering after ranking starves the result page and lets hidden documents decide the answer | Build the index from visible documents only | 9 |
| Hidden knowledge looks like ignorance | A user who cannot see the relevant incidents gets a wrong guess | Abstention, plus a note that part of the knowledge base was not searched | 9 |
| Knowledge goes stale | New kinds of incident are unknown until someone teaches the system | Write resolved incidents back to the index | 12 |
| Instructions inside retrieved text | A log line can carry text aimed at the model | Screen and redact tool output; rely on least privilege and human approval | 10 |

Not covered: index freshness under load, and embedding drift when the embedding model is replaced.

## Try it

Developed on Python 3.13; the test suite also passes on 3.11. Nothing in this section needs an API key.

```bash
python -m venv .venv
source .venv/bin/activate                         # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                               # the test suite
python -m triage.cli triage INC-T-0074            # triage one incident
python -m triage.cli triage INC-T-0074 --trace    # the same, with the time each step took
python -m triage.cli bench                        # latency of every retrieval method on your machine
python -m triage.cli gen-data                     # regenerate the dataset (same seed, same data)
python -m triage.cli experiments                  # re-run experiments 1-12, rewrite results/ and the table above

pip install -r requirements-embeddings.txt        # optional: a small pre-trained embedding model
python -m triage.cli embed-experiments            # re-run experiment 13
```

### One incident, end to end

`INC-T-0074` is titled "dns-resolver degraded in ap-east: users asked to sign in repeatedly". One of its log lines names a key id, `kid-3800`.

```text
$ python -m triage.cli triage INC-T-0074 --explain
Incident INC-T-0074  (Sev 3, dns-resolver, ap-east)
Probable cause : Authentication token failures  [auth_token_failure, agreement 100% of similar incidents]
Owner team     : platform-identity
History match  : INC-H-0095
Guide          : TSG-011 Troubleshooting guide: Authentication token failures (linked from similar incidents)
Proposed fix (needs engineer approval):
  1. Repeat of INC-H-0095: Refresh the signing key set on all validators.
  2. Re-publish the previous signing key until every validator has the new one.
  3. Extend key overlap during rotations so old tokens stay valid.
Questions for the owning team:
  - Was a signing key rotated recently?
  - Do all validators hold the current key set?
Similar past incidents:
  INC-H-0230  auth_token_failure   vpn-concentrator degraded in eu-west: users asked to sign in repeatedly
  INC-H-0400  auth_token_failure   telemetry-ingest: users asked to sign in repeatedly (us-east)
  INC-H-0097  auth_token_failure   Degraded load-balancer in us-east
  INC-H-0316  auth_token_failure   Service-to-service calls unauthorized on dns-resolver in ap-south
  INC-H-0088  auth_token_failure   route-controller degraded in us-west: callers locked out
Evidence paths in the incident graph (graph predicts auth_token_failure):
  artifact kid-3800 -> incident INC-H-0095 -> cause auth_token_failure -> guide TSG-011 -> team platform-identity
  similar incident INC-H-0230 -> cause auth_token_failure -> guide TSG-011 -> team platform-identity
  service dns-resolver -> incident INC-H-0061 (+3 more) -> cause auth_token_failure -> guide TSG-011 -> team platform-identity
  similar incident INC-H-0400 -> cause auth_token_failure -> guide TSG-011 -> team platform-identity
  similar incident INC-H-0097 -> cause auth_token_failure -> guide TSG-011 -> team platform-identity
  similar incident INC-H-0316 -> cause auth_token_failure -> guide TSG-011 -> team platform-identity
```

The history match is correct: `INC-H-0095` is the same key id failing on the same service in another region.

### The same incident for someone who may not see it

Authentication and certificate incidents are restricted to the identity team. A responder on another team searches an index that does not contain them:

```text
$ python -m triage.cli --team net-dns --role responder triage INC-T-0074
Incident INC-T-0074  (Sev 3, dns-resolver, ap-east)
Not confident  : only 20% of similar incidents agree on a cause (floor 60%). No fix proposed; escalate to an engineer.
Best guess     : Link packet loss or hardware fault [link_packet_loss], owner dc-ops, guide TSG-010
History match  : none
Note           : some past incidents and guides are restricted to another team and were not searched.
Similar past incidents:
  INC-H-0014  link_packet_loss     Throughput collapsing on vpn-concentrator in eu-north
  INC-H-0402  dependency_timeout   telemetry-ingest degraded in eu-west: threads waiting on outbound calls
  INC-H-0269  quorum_loss          Degraded load-balancer in us-east
  INC-H-0340  bad_deployment       edge-gateway: throwing unhandled exceptions (us-east)
  INC-H-0265  dns_failure          Degraded auth-proxy in us-west
```

The guess is wrong, and the report says so in the only way it can: the neighbours disagree, so no fix is proposed, and part of the knowledge base was not searched.

### Where it is wrong

`INC-T-0342` is a configuration rollout that the pipeline calls a dependency timeout, with 4 of 5 neighbours agreeing:

```text
$ python -m triage.cli triage INC-T-0342
Incident INC-T-0342  (Sev 4, telemetry-ingest, eu-west)
Probable cause : Downstream dependency timeout  [dependency_timeout, agreement 80% of similar incidents]
Owner team     : platform-data
History match  : none
Guide          : TSG-007 Troubleshooting guide: Downstream dependency timeout (linked from similar incidents)
Proposed fix (needs engineer approval):
  1. Open the circuit breaker and serve the degraded path.
  2. Reduce the retry budget to stop amplifying load on the dependency.
  3. Engage the owning team of the slow dependency with the trace ids.
Questions for the owning team:
  - Which dependency is slow, and is its owner already engaged?
  - Are retries amplifying the load on the dependency?
Similar past incidents:
  INC-H-0473  dependency_timeout   edge-gateway: availability alert (eu-west)
  INC-H-0006  dependency_timeout   dns-resolver: threads waiting on outbound calls (us-east)
  INC-H-0110  config_rollout       dns-resolver: a spike in denied calls (us-east)
  INC-H-0474  dependency_timeout   route-controller error rate high in us-west
  INC-H-0086  dependency_timeout   Threads waiting on outbound calls on route-controller in us-east
```

The incident report itself is misleading: it says a slow dependency was suspected and not confirmed, and two of its three log lines are generic. The one specific line, a validation failure in a policy file, is outvoted. Abstention does not catch this one; it is one of the wrong answers left above the confidence floor in experiment 8.

### The demo page

The same report on one screen, for showing the project to someone:

```bash
pip install -r requirements-ui.txt                # optional: Streamlit
streamlit run app.py
```

It opens on `INC-T-0074`. Change the team in the sidebar and the report loses its fix, as in the section above. Pick `INC-T-0342` and open the answer key to see a confident answer that is wrong. At the bottom, paste text to see what the screening removes and what it lets through.

The page calls no language model and says so at the top: what it shows is the deterministic pipeline. It only draws. Everything on it is worked out in `triage/demo.py` by the code the command line uses, and a test compares the two. It shows who may approve a fix and records no decision.

## The agent

The agent is a Semantic Kernel `ChatCompletionAgent` with four plugins that expose five tools: search past incidents, find a recurrence, search guides, read recent logs and suggest an owner. It is told nothing about the dataset; everything it reports has to come from tool calls. Around it, in the order they act:

| Layer | What it does | Code |
|---|---|---|
| Data visibility | The agent's indexes are built from what its user's team may see | `store.py` `for_user` |
| Tool permission | A role that may not call a tool gets a denial, not a result | `filters.py`, `access.py` |
| Output cleaning | Secrets are redacted and instruction-like lines removed from tool output before the model reads it | `filters.py`, `guardrails.py` |
| Audit log | Every tool call is recorded: who, which tool, allowed, denied or failed, what was cleaned, how long it took | `filters.py` |
| Review (optional) | A second agent with no tools reads the draft and the evidence, and can send the draft back once | `review.py` |
| Schema check | The answer must be the JSON object the prompt specifies: every key present, every value of the stated type, confidence between 0 and 1 | `agent.py` `parse_report` |
| Grounding check | Every cited incident or guide id must exist and be visible to the user, and a claimed repeat must be of a past incident | `agent.py` `grounding_problems` |
| Abstention | No fix is proposed if the model's confidence is below the floor, if the similar incidents disagree, if a citation fails the grounding check, or if the reviewer's objections were not resolved | `agent.py`, `review.py` |
| Approval gate | A fix counts as accepted only after a user with the approver role says yes | `agent.py` `approval_gate` |

No tool changes anything. The approval gate records a decision; this demo never executes a fix.

```bash
pip install -r requirements-agent.txt                             # with uv: add --prerelease=allow
cp .env.example .env                                              # add an OpenAI or Azure OpenAI key and model
python -m triage.cli triage INC-T-0074 --llm                      # agent report, tool-call audit log, approval prompt
python -m triage.cli triage INC-T-0074 --llm --review --judge     # with the reviewer, plus a faithfulness verdict
python -m triage.cli eval-agent --limit 20 --prompt v2_grounded   # agent against the deterministic baseline
python -m triage.cli eval-agent --limit 20 --prompt v1_minimal    # the same with the thin prompt
python -m triage.cli eval-agent --limit 20 --review --judge       # with the reviewer, graded by the judge
```

`eval-agent` reports, next to the deterministic pipeline on the same incidents: root-cause and owner accuracy, recurrence precision and recall, how often a wrong cause came with a fix on the table, how many answers were malformed, ungrounded or withheld, faithfulness as graded by the judge and how often the judge agrees with two model-free checks, and model calls, tokens and latency per incident. Set `PRICE_PER_1M_INPUT_TOKENS` and `PRICE_PER_1M_OUTPUT_TOKENS` in `.env` to add a cost estimate. Each run writes `results/agent_eval_<configuration>.json` and rebuilds the table below, one row per configuration.

Two kinds of failure are kept apart. An answer that breaks the output contract is a result about the model: it is counted as malformed and scored as wrong. A call that the model service refuses or never receives (wrong key, unknown model, quota, no network) is not a result. It stops the run with a one-line error, and since the files are written only after the last incident, a run that did not finish leaves nothing behind.

<!-- agent:start -->
No live-model results are included. Run `python -m triage.cli eval-agent` with your own key and this table is filled in from `results/agent_eval_*.json`.
<!-- agent:end -->

The agent, the reviewer and the judge are tested without a model, at two levels:

- **A scripted model** (`tests/fakes.py`) replaces the model inside Semantic Kernel. The real plugins, the real filter and the real conversation threads run around it. This covers the control flow, including a model that passes a wrong argument, asks for several tools at once, or answers outside the contract.
- **A stand-in for the API** (`tests/test_real_connector.py`) keeps the real OpenAI connector and replaces only the network. The requests this project would send are read as they would leave the machine: the prompt, the tool list, no log line before a tool asks for it, and no secret or injected instruction from a log line at all. The responses go through the real parsing, so tool calls, token usage and API errors are handled by the code that would handle them in production.

Neither level says anything about how a real model behaves. Whether the agent beats the deterministic baseline, whether the longer prompt beats the short one and whether the reviewer earns its extra model calls are open questions that `eval-agent` exists to answer with your model.

Built on Semantic Kernel 1.48 for Python. Microsoft Agent Framework is the announced successor to Semantic Kernel; this code has not been ported to it.

## What has been run and what has not

| Part | Status |
|---|---|
| Experiments 1 to 12 | Run. Results committed. A test reproduces them exactly on Linux x86-64 across the library versions listed in `requirements.txt`, and is skipped elsewhere |
| Experiment 13 with the static `wordllama` model | Run. Results committed; reproduced by a test under the same conditions when the package is installed |
| Experiment 13 with API embeddings | Not run against a real embedding model. Tested against a stand-in for the API: batching, caching, and repeated calls over a real local connection |
| Experiment 13 with a transformer encoder and the cross-encoder | Not run. The code is tested with a fake model |
| Agent, reviewer, judge, token accounting | Not run against a language model. Tested with a scripted model and with the real connector against a stand-in for the API |
| Agent results | None. `eval-agent` produces them with your key |
| Context files (`AGENTS.md`, `docs/PRD.md`) | Checked against the code by tests. No coding agent was run with and without them; the saving is argued in the concepts guide, not measured |
| Demo page (`app.py`) | Run in headless Chrome on Linux with Streamlit 1.68.0, and driven by tests without a browser. It calls no model |

Once you have run `eval-agent` or another embedding backend, the rows of this table and of the one under "What is covered" that say no results exist are yours to update.

## Limits

- **Synthetic data.** The generator's difficulty settings were adjusted after a first version proved too easy (every method above 95%). The absolute numbers are therefore a design choice. Only comparisons between methods on the same data mean anything, and only for this data.
- **One static embedding model, no vector database.** Experiment 13 was run with a small static model. A small inverted-file index stands in for a vector index. The failure modes are the familiar ones; the numbers are not transferable.
- **The fine-tuning comparison is an analogy.** Experiment 12 uses a small classifier as the model whose knowledge is in its weights. No language model is fine-tuned.
- **The chunking experiment uses glued documents.** Three handbooks made from 15 short guides, not real long documents.
- **The graph is hand-built** from structured fields with hand-set edge weights. It is graph retrieval, not Microsoft's GraphRAG, which extracts entities with an LLM and summarises communities.
- **The re-ranker is a logistic regression** over eight signals, not a cross-encoder.
- **The red-team lists were written by the author of the patterns** they test.
- **Access control is a sketch:** three roles and one restricted class of incident. Open incidents and their logs are visible to every responder.
- **Small sample.** 180 eval incidents; see the confidence intervals and sign tests.
- **The demo page is for showing, not for use.** There is no sign-in: the acting user is picked from a list. It shows who may approve a fix and records no decision, and it does not run the agent.

## Layout

```text
triage/
  data_gen.py           synthetic incidents and guides (seeded)
  retrieval.py          BM25 (from scratch), TF-IDF, LSA, rank fusion
  embeddings.py         pre-trained embeddings behind one interface, disk cache, dense index
  routing.py            root cause vote, owner routing, recurrence rule
  rerank.py             candidate pool + learned re-ranker
  graph.py              incident knowledge graph, personalized PageRank, evidence paths
  ann.py                inverted-file index for approximate search
  chunking.py           chunking strategies, context assembly under a word budget
  knowledge.py          knowledge in an index (write-back) and in weights (classifier)
  access.py             roles, tool permissions, document visibility
  guardrails.py         secret redaction, injection screening, abstention
  redteam.py            the two attack lists used in experiment 10
  store.py              dataset loading, indexes, permission-trimmed views
  offline.py            deterministic triage report (no model)
  plugins.py            Semantic Kernel plugins (the agent's tools)
  filters.py            tool-call filter: permissions, cleaning, audit log, timing
  prompts.py            versioned prompts for the agent, the reviewer and the judge
  agent.py              the agent, schema and grounding checks, approval gate
  review.py             the reviewer agent and the bounded revise loop
  judge.py              faithfulness grading by a second model, with model-free cross-checks
  tracing.py            spans, token usage, cost estimate, latency percentiles
  evaluate_agent.py     agent-versus-baseline harness and its results table
  experiments.py        experiments 1-12 and the result tables
  experiments_dense.py  experiment 13: pre-trained embeddings
  metrics.py            hit rate, MRR, bootstrap interval, paired sign test
  cli.py                command line
  demo.py               what the demo page shows, as plain data (no Streamlit)
tests/                  unit tests; agent tests with a scripted model and against a stand-in for the API;
                        tests that hold the README and the docs to the results
data/                   generated dataset (JSON Lines)
results/                results.json, embeddings.json and their Markdown reports, all generated
docs/CONCEPTS.md        every concept explained from the basics, with worked examples
docs/DESIGN_NOTES.md    how each part is built and why
docs/PRD.md             requirements, each with the tests that check it
AGENTS.md               commands and rules for coding agents, and people, who change the code
app.py                  the demo page (Streamlit); it draws what triage/demo.py returns
```

## License

MIT. See [LICENSE](LICENSE).
