# Design notes

How each part is built, why it is built this way, and what it leaves out. Numbers live in the README and in `results/RESULTS.md`; this file does not repeat them. For the ideas themselves, explained from the basics, read [`CONCEPTS.md`](CONCEPTS.md) first.

## 1. Data

`triage/data_gen.py` writes three files from one seed: 480 past incidents with their root cause, owner and resolution; 360 new incidents whose labels sit under a separate `labels` key; and 15 guides (one per root cause plus three generic ones that act as distractors). There are 12 root causes, 8 services and 6 regions.

Labels never reach retrieval or a model. `incident_text` builds every query and every indexed document from title, summary and log lines only, and tests check that the labels are absent from both the text and the agent's prompt.

Retrieval is made non-trivial on purpose:

- **Paraphrase gap.** Each symptom has four phrasings. Past incidents mostly use the first two, new incidents the last two.
- **Thin reports.** Many titles are just an alert name, the suspected cause is stated half the time, and half of the log lines are generic.
- **Wrong hypotheses.** Some reports mention a symptom of another cause that was suspected and not confirmed.
- **Recurrences.** About 30% of new incidents repeat a past one and reuse its artifact (a certificate, a build id, a key id); some recur in another region and some never name the artifact.

These settings were adjusted after a first version proved too easy. The absolute numbers are therefore a design choice.

## 2. Evaluation protocol

- New incidents are split in two halves by id. Every choice is made on the **dev** half: the retrieval method per corpus, similarity thresholds, the recurrence rule, the graph's restart probability, the re-ranker's training, the fixed chunk size, the classifier's regularisation. Every reported number comes from the **eval** half.
- Ranking is scored with hit@k and mean reciprocal rank, with a percentile-bootstrap 95% interval on hit@1.
- Two methods run on the same incidents are compared with a **paired** test: count the incidents one fixes and breaks relative to the other and apply an exact sign test. Overlapping intervals say little about paired data; the split of disagreements says more.
- Tests keep the repository honest with itself: the code's defaults must equal the choices made on dev, every generated table in the README must equal its result file, each sentence of interpretation in the README is asserted against the numbers, the command output shown in the README is compared with real output, and the worked examples in `CONCEPTS.md` are recomputed.
- The committed results are re-computed by a test and compared to nine decimals. The same numbers came out with four combinations of Python, numpy and scikit-learn (`tests/versions.py` lists them). Within that range the test runs; on another platform or a later release it is skipped instead of failed, because a different linear-algebra library may change a float in its last decimals without anything being wrong.

## 3. Retrieval (`retrieval.py`)

The tokeniser keeps identifiers such as `et-3/14/3` or `atlas-policy-v7.json` as one token, because an exact artifact match is the strongest sign of a recurrence.

Interchangeable indexes, all with the same two methods:

- **BM25**, written out in full (k1 = 1.5, b = 0.75), so document frequencies are available to the recurrence rule.
- **TF-IDF** with sublinear term frequency and cosine similarity.
- **LSA**: TF-IDF reduced to 64 dimensions with truncated SVD. It plays the role of a dense embedding while needing no model download or key.
- **Rank fusion**: reciprocal rank fusion of any rankers, `score(d) = sum of 1 / (60 + rank)`. `HybridIndex` is BM25 plus LSA.

Fusion by rank gives each ranker an equal vote. When one ranker is clearly weaker, that vote drags the fused ranking below the better ranker alone (experiments 1 and 13). The method is therefore chosen per corpus on dev instead of assuming that hybrid is best.

Experiment 2 varies the query, not the ranker: title only, title and summary, or title, summary and log lines.

## 4. Pre-trained embeddings (`embeddings.py`, `experiments_dense.py`)

One interface, `Embedder`, with three backends: a static model that ships inside the `wordllama` package, transformer encoders through `fastembed`, and API models through Semantic Kernel's OpenAI and Azure OpenAI embedding services. `DenseIndex` does exact cosine search over the vectors and plugs into the same `Retriever` as the other indexes. `CachedEmbedder` stores every vector on disk under a hash of its text, in one file per model.

Experiment 13 lives in its own module because it needs an optional package. Nothing in it is tuned, so there is no dev choice; every number is from the eval half. The model that ships with the package writes `results/embeddings.json`, and the README table is generated from that file. A run with any other model writes files named after that model and does not touch the README. The README's wording describes the shipped run and is asserted against it by tests, so a second model must not silently replace the numbers that wording is about.

Before any search runs, every text the experiment needs is embedded in one call, and a caching embedder answers each later lookup from disk. With an API model this turns several hundred one-text requests into a few batches.

Status of the backends: only `wordllama` has been run against its real model. The API backend is tested against a stand-in for the API, including over a real local connection. That test found a defect the stand-in service of the unit tests could not show. The backend started a new event loop for every call, while the API client keeps its connections open and a connection belongs to the loop it was opened on, so every second call failed with "Event loop is closed". The backend now keeps one loop for its lifetime. For the same reason the command line closes the agents' connections before its own event loop ends (`close_agents`). The `fastembed` backend was written against the installed library's interface and is exercised with a fake model only, because the machine this was built on could not download a model. The conclusions of experiment 13 are about a static model and should not be read as conclusions about contextual ones.

## 5. Routing and recurrence (`routing.py`)

**Root cause** is a majority vote among the five nearest past incidents.

**Owner.** Some causes always belong to one team (certificates go to identity); others belong to whoever owns the affected service. Voting on the owner of similar incidents mixes those cases. Predicting the cause first and then applying the routing rule separates them (experiment 3). The rule used is the generator's own, so the experiment shows the value of the structure, not of learning it.

**Recurrence.** A repeat is detected by a shared *rare identifier*: a token that looks like an identifier (contains `.`, `_`, `/` or `-`, or mixes letters and digits) and occurs in at most three past incidents. Requiring the same service, or the same service and region, trades recall for precision; the variant is chosen on dev. Text similarity fails at this task because the nearest neighbour of a new incident is usually another incident of the same kind, not the same incident (experiment 4).

## 6. Re-ranking (`rerank.py`)

Two stages. Stage one pools the top 20 candidates of BM25, TF-IDF and LSA. Stage two scores each candidate with a logistic regression over eight signals: the three scores, the three reciprocal ranks, whether the service matches, and how many rare identifiers are shared. It is trained on the dev incidents, with a candidate counted as positive when it has the same root cause.

Pool recall, the share of incidents with at least one correct candidate in the pool, is the ceiling for stage two and is reported with the result.

The re-ranker scores higher than the best single ranker, but the paired test does not establish the difference on this sample (experiment 5), so it is not part of the default pipeline. The usual production choice is a cross-encoder; experiment 13 runs one when the `fastembed` backend is used.

## 7. Graph retrieval (`graph.py`)

Nodes are past incidents, services, regions, artifacts (rare identifiers), root causes, guides and teams. An incident is linked to its service, region, artifacts and root cause; a root cause to its guide and, where the owner is fixed, its team. Edge weights are hand-set constants.

A new incident enters through what is known about it: its service, its region, any artifact it names and the past incidents that text search returned (weighted by rank). Personalized PageRank spreads that evidence by power iteration. The root-cause node that collects the most mass is the prediction; the walks from the evidence to that node are a readable explanation (`triage --explain`). Only the restart probability is selected on dev.

This is graph retrieval over an entity graph built from structured fields. It is not Microsoft's GraphRAG, which extracts entities with an LLM and summarises graph communities.

On this data the graph does not beat the plain vote by more than chance, and without text search it is weak (experiment 6). What it adds is the explanation path.

## 8. Approximate search (`ann.py`)

The inverted-file (IVF) index clusters the vectors once with k-means and, at query time, searches only the `nprobe` clusters whose centroids are nearest. Fewer probes mean fewer comparisons and more true neighbours missed, and the result carries no sign of the loss. Graph-based indexes such as HNSW have the same trade-off behind a different setting.

Experiment 7 reports recall against exact search for each `nprobe` on LSA vectors, and experiment 13 repeats it on pre-trained embeddings. Experiment 7 also shows a trap: on this data the task metric rises as recall falls, because the clusters line up almost perfectly with root causes and one cluster acts as a topic filter. That is an artifact of the data, which is why recall is the number to track.

## 9. Chunking (`chunking.py`)

The guides are a few sentences each, too short to need chunking, so the 15 guides are glued into three handbooks of five guides. Every word keeps a note of its guide, section and sentence, which lets the experiment score a context exactly instead of by string matching.

Six strategies are compared: the whole handbook, fixed windows of four sizes with and without half overlap, small windows returned with their neighbours, one chunk per guide (cut at headings), one chunk per section, and a section match that returns its whole guide.

For every incident the chunks are ranked with TF-IDF and packed into a context of a fixed number of words; words are never added twice and the last chunk is cut where the budget ends. The score is whether every mitigation step of the right guide is in the context in full, plus the share of the context that belongs to the right guide. Two budgets are reported. The best fixed-window setting is chosen on dev.

One caution is written into the results: the guides are close to 100 words each, so 100-word windows fall near guide boundaries by luck.

## 10. Knowledge updates (`knowledge.py`)

Two stores of the same knowledge. `RetrievalMemory` is an index of incidents with a vote on top; learning is `write_back`, an append. `CauseClassifier` is TF-IDF features and a logistic regression; learning is training again. The classifier stands in for any model whose knowledge is in its weights. It is not a fine-tuned language model.

Experiment 12 has three parts: both stores built from the same past incidents; both after the 180 dev incidents are resolved (the index by write-back, the classifier retrained and not retrained); and a root cause removed from everything, then reintroduced through a few resolved examples, for each of the 12 causes in turn. The classifier's regularisation is chosen on dev.

The last row of the third table is zero by construction: a classifier cannot answer with a label it was never trained on. The experiment's content is in the other rows: how fast each store recognises the new cause, and that only one of them needs a training run to do it.

## 11. Abstention (`guardrails.py`, `offline.py`, `agent.py`)

Confidence is the share of the five nearest past incidents that agree with the predicted cause. Below the floor (3 of 5) the report shows the evidence, proposes no fix and says to escalate. Experiment 8 gives the coverage and the remaining wrong answers for several floors; choosing the floor is a product decision.

The agent's answer includes its own confidence. A model's self-reported confidence is not calibrated, so it is not trusted alone: the agent's fix is withheld if its confidence is below the floor, if the similar incidents disagree, if any citation fails the grounding check, or if a reviewer's objections were not resolved.

## 12. Access control (`access.py`, `store.py`, `filters.py`)

Two separate questions, enforced in two places.

**Which tools may this role call?** Viewers may search; responders may also read logs, check recurrence and ask for routing; approvers may also approve a fix. A Semantic Kernel function-invocation filter checks the role before any tool runs and returns a denial the model can report.

**Which documents may this team see?** Past incidents and guides about authentication and certificate failures are restricted to the identity team. `KnowledgeBase.for_user` builds a view whose indexes contain only visible documents, so a restricted document cannot appear in a result or influence a score, a vote or a document frequency.

Experiment 9 compares this with the common shortcut of ranking over everything and filtering afterwards. The shortcut leaves the user with a nearly empty result page and with a predicted cause that hidden documents decided. Trimming has its own cost: a user who cannot see the relevant incidents gets a wrong best guess. Abstention catches most of those, and the report states that part of the knowledge base was not searched.

Rebuilding indexes per user is fine at this size. A real system would filter inside the index by metadata or keep one partition per access group.

Limits: three roles, one restricted class. Open incidents and their logs are visible to every responder, because their cause is not yet known.

## 13. Guardrails

In the order they act on an agent run:

1. **Data visibility and tool permissions** (section 12).
2. **Output cleaning.** Every tool result passes through the filter before the model reads it. Secrets are replaced by placeholders (bearer tokens, API keys, `password=` style assignments, e-mail addresses, IPv4 addresses). Lines that read like instructions to the model are replaced by a marker.
3. **Audit log.** Each tool call is recorded with user, role, tool, argument names, decision (allowed, denied or failed), what was cleaned, how long it took and how much text it returned.
4. **Schema check.** The answer must be one JSON object with the eight required keys, each of the stated type, and a confidence between 0 and 1. Anything else raises `MalformedAnswer`. Nothing is repaired, with one exception: "none" or "null" written as text for the history match is read as no match.
5. **Grounding check.** Every cited id must exist in the view the user may see (the incident under triage may be cited as well); a history match must be a past incident; cause and team must be known values.
6. **Abstention** (section 11).
7. **Approval gate.** Only a user with the approver role can accept a fix, and nothing is executed.

Experiment 10 measures layer 2 and finds what pattern matching always finds: no false alarms on ordinary text, full marks on the phrasings it was written for, and nothing on reworded, translated, encoded or split variants. The design therefore does not rest on it. What limits the damage of an injected instruction is structural: no tool has a side effect, the agent cannot see more than its user, citations are verified, and a person approves.

Known false positive: the IPv4 pattern also redacts dotted version numbers such as `4.12.0.881`.

## 14. The agent (`agent.py`, `plugins.py`, `prompts.py`)

A Semantic Kernel `ChatCompletionAgent` with automatic function calling, limited to eight tool rounds. The four plugins wrap the same retrieval and routing functions as the deterministic pipeline, so anything the agent reports can be checked against that code. The incident's log lines are left out of the prompt on purpose, so the agent has to fetch them through a tool.

`triage_with_agent` is three steps that can be reused separately: `ask_agent` (one turn, returns the answer and the conversation thread), `parse_report` (schema check) and `check_report` (grounding and abstention). The thread of the latest run is kept on the session, because the reviewer and the judge both need the tool results the agent saw.

Two prompts are kept side by side. `v1_minimal` states the task and the output format. `v2_grounded` adds a role, a tool plan, a grounding rule ("cite only ids the tools returned") and the rule that tool output is data, not instructions. `eval-agent` runs either one against the deterministic baseline on the same incidents.

A tool answers a wrong argument instead of raising: an unknown incident id or service comes back as an error the model can read and correct on the next round. If a tool call fails anyway, for example on an argument of the wrong type, the filter records it as failed and Semantic Kernel hands the error text to the model.

`eval-agent` keeps two kinds of failure apart. An answer that breaks the output contract is a result about the model: it is counted as malformed and scored as wrong. A call that the model service refused or never received is not a result, and counting it would record an outage as the model being wrong. It stops the run, and because the result files are written after the last incident, an unfinished run saves nothing.

**Testing without a model.** Three techniques, each showing something the one before cannot:

1. A scripted model inside Semantic Kernel (`tests/fakes.py`). The plugins, the filter, the threads and the checks are real. It is also used to rehearse misbehaviour: a wrong argument, several tools in one turn, an answer in a code fence, a value of the wrong type.
2. The real OpenAI connector with the network replaced (`tests/test_real_connector.py`). Every request is read as it would leave the machine, and the responses are parsed by the real code, which covers the request format, token usage and API errors.
3. A local HTTP server and a real connection (one test in `tests/test_embeddings.py`). This is the only one of the three that opens connections, and it found the event-loop defect described in section 4.

None of them shows how a real model behaves.

Two things learned from Semantic Kernel 1.48 while building this:

- A plugin function parameter named `service` collides with the kernel's own AI-service injection and fails with `KernelServiceNotFoundError`. The routing tool's parameter is called `affected_service`.
- Passing plugins to the agent as a dictionary did not register them under the dictionary's keys, and tool calls failed with "plugin not found". Registering each plugin on an explicit `Kernel` with `add_plugin(plugin, plugin_name=...)` fixes the names.

## 15. A second agent: the reviewer (`review.py`)

The reviewer is a `ChatCompletionAgent` with its own prompt and no tools. It receives the incident, the draft and the tool results from the triage agent's thread, cut off at a character budget with a visible note when something was left out. It answers with a JSON verdict: approve or revise, with reasons.

On revise, the reasons are sent to the triage agent in its original thread, so it still has its draft and its evidence and may call tools again. Each review starts a new thread, so the reviewer is not anchored by its earlier verdict. One revision is allowed. If the reviewer still objects after it, the review is marked unresolved and the fix is withheld. A verdict that is not in the expected format is recorded as invalid and neither approves nor blocks anything.

The final answer goes through the same schema, grounding and abstention checks as without a reviewer. The reviewer's model calls are added to the run's usage.

## 16. The judge (`judge.py`)

Used only in evaluation. The judge sees the report and the tool results and answers three kinds of yes/no question: is the cause supported, is each fix step found in the evidence, is the summary supported. The faithfulness score is the share of "yes", computed in code. A verdict with the wrong number of step answers or non-boolean values counts as a judge failure, not as a score.

Each verdict is stored next to a model-free check of the same fix steps (most of a step's words present in one evidence item). `eval-agent --judge` reports how often the judge agrees with that check and with the label for the cause.

The judge runs on the same model as the agent, so the two can share blind spots. `open_checker` accepts a different model service for an independent judge.

## 17. Cost and latency (`tracing.py`)

`Trace` records named spans with durations; the deterministic pipeline fills one on every run and `triage --trace` prints it. For the agent, the tool filter writes each call's duration and result size into the audit log, and `usage_from_messages` adds up the token usage that the API reported for every model call in the thread, including the intermediate tool-calling turns. Prices are read from the environment; without them only tokens are reported.

`eval-agent` reports model calls, tool calls and tokens per incident, a cost estimate when prices are set, and median and 95th-percentile latency for the agent and the baseline. `bench` prints the latency of every retrieval method. Timings are never stored in the repository.

## 18. Context files for coding agents (`AGENTS.md`, `docs/PRD.md`)

Written after the first version of the code, from rules the project already followed. The concepts guide explains why such files save tokens; these are the choices made here.

- **One instruction file, with the convention's name.** `AGENTS.md` is read by many tools. No tool-specific copy is kept, because two files that say the same thing drift apart.
- **A word limit, enforced.** The file is sent with every request of a session, so a test fails when it passes 400 words. Commands, rules and pointers stay; explanations live in the documents it points to.
- **Only what an agent would not find quickly.** That results are generated and never typed is said once, inside `triage/experiments.py`. An agent asked to update a number in the README would type it and fail the tests. That is the kind of line that earns its place.
- **Requirements name their tests.** Each row of `docs/PRD.md` ends in the tests that check it, so "is this requirement still met" is answered by running them. Where a requirement has a known limit (the injection patterns), the row says so and names the test that keeps the limit visible.
- **The files are tested like code.** `tests/test_context_files.py` fails when a command, path or test they name no longer exists. A stale instruction is followed with confidence, which is worse than no instruction.
- **Not measured.** No coding agent was run with and without these files.

## 19. The demo page (`app.py`, `triage/demo.py`)

One screen for showing the project to someone: an incident, the report, its evidence, and what changes when the acting user changes.

- **A page that only draws.** `app.py` imports Streamlit and `triage/demo.py` and nothing else from the project; a test reads its imports. Everything on the page is built in `demo.py` by the calls the command line makes, and a test compares the page's report with the command line's output, as JSON and as printed text. A report worked out a second time inside the page would drift from the first.
- **Streamlit, because the page is not the product.** One Python file, no HTML and no JavaScript. Streamlit runs the whole file again on every change of a control, which is wasteful for a real application and makes a page of this size easy to read from top to bottom. It is an optional install.
- **Tested at two levels, both without a browser.** `tests/test_demo.py` checks the data and needs no Streamlit. `tests/test_app.py` drives the page with Streamlit's own test client and is skipped when Streamlit is not installed.
- **It says what it is.** The first lines on the page say that the data is synthetic and that no model is called. The report is the deterministic pipeline's; shown without that sentence it would pass for the agent's.
- **The sentences on the page are tested.** The tour line and the screening example make claims: which incident is a repeat, which answer is wrong, which attack gets through. A test checks each one, so the page cannot keep saying something the data no longer does.
- **The answer key is for the presenter.** It puts the labels next to the report so that a wrong answer is visible as wrong. Neither the search nor the acting user sees labels.
- **The permission is shown; no decision is recorded.** The page says whether the chosen role may approve a fix. It has no approve button: `approval_gate` in `triage/agent.py` is wired to the agent's command only.
- **No sign-in.** The acting user is picked from a list, which is how a demo shows the effect of a team or a role. In anything real the user would come from the identity provider, never from the page.
- **Not built:** the agent on the page, and anything that stores state.

## 20. What has been run and what has not

| Part | Status |
|---|---|
| Experiments 1 to 12 | Run; results committed; reproduced exactly by a test on Linux x86-64 across the library versions in `requirements.txt` (`tests/versions.py`), skipped elsewhere |
| Experiment 13 with the `wordllama` model | Run; results committed; reproduced by a test under the same conditions when the package is installed |
| Experiment 13 with API embeddings | Not run against a real embedding model; tested against a stand-in for the API over a real local connection |
| Experiment 13 with `fastembed`, cross-encoder | Not run; code tested with a fake model |
| Agent, reviewer, judge, usage accounting | Not run against a model; tested with a scripted model and with the real connector against a stand-in for the API |
| Agent results | None; `eval-agent` produces them with your key |
| Context files (`AGENTS.md`, `docs/PRD.md`) | Checked against the code by `tests/test_context_files.py`; their effect on a coding agent was not measured |
| Demo page (`app.py`) | Run in headless Chrome on Linux with Streamlit 1.68.0; driven without a browser by `tests/test_app.py`; calls no model |

## 21. Next steps

- Run `eval-agent` with a real model for both prompts, with and without the reviewer, with the judge, and commit the generated results with the model's name.
- Run experiment 13 with a contextual embedding model and its cross-encoder (`--backend fastembed`).
- Have someone else write the injection test set.
- Give a coding agent one fixed task with and without `AGENTS.md`, and compare the tokens used and whether the tests pass.
- Replace the IVF sketch with a real vector index and repeat experiments 7 and 9 on it.
- Let the demo page record a decision: a button that calls `approval_gate` for an approver and shows the refusal to anyone else, with a test for each. Put the call in `triage/demo.py`, not in `app.py`.
- Add the agent to the demo page as a second mode, labelled as such, once `eval-agent` has been run against a real model.
