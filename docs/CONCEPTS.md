# Concepts: the ideas behind the code

A study guide to every idea this repository uses, written to be read from top to bottom.

Each entry has the same shape:

- **In one sentence**: the idea.
- **How it works**: the mechanism, with a small worked example where numbers help.
- **In this repository**: the file, the command and the experiment.
- **Check yourself**: questions whose answers are in the entry.

Two rules were followed while writing it. Results are quoted in words only; the numbers are in the [README](../README.md) and in [`results/RESULTS.md`](../results/RESULTS.md), and tests fail if a sentence here stops matching them. Every worked example is recomputed by `tests/test_docs.py`.

Part 1 is background on language models. This repository does not implement or measure anything in it; it is here because the rest does not make sense without it.

**Contents**

1. [Language model basics](#part-1-language-model-basics): tokens, sampling, hallucination, prompting, where knowledge can live
2. [Retrieval](#part-2-retrieval): lexical search, embeddings, fusion, re-ranking, chunking, vector indexes, graphs, filtering
3. [Decisions and safety](#part-3-decisions-and-safety): votes and rules, abstention, guardrails, access control
4. [Agents](#part-4-agents): tool calling, Semantic Kernel, a second agent, memory, context files for coding agents
5. [Evaluation and operations](#part-5-evaluation-and-operations): metrics, significance, judging answers, cost and latency, testing without a model
6. [Glossary](#glossary)

---

## Part 1: Language model basics

### 1.1 Tokens and the context window

**In one sentence.** A model reads and writes tokens, which are pieces of words, and it can only take a limited number of them per request.

**How it works.** Before a model sees any text, a tokenizer cuts it into tokens. Common words are usually one token. Rare words and identifiers are cut into several pieces. One real example: the tokenizer bundled with the `wordllama` package cuts `kid-3800` into six pieces: `kid`, `-`, `3`, `8`, `0`, `0`. Other tokenizers cut differently, but an identifier almost never survives as one token. A common rule of thumb for English is about four characters per token.

The context window is the largest number of tokens a model accepts in one request, input and output together. Everything has to fit into it: the instructions, the descriptions of the tools, the conversation so far, every tool result and every retrieved document.

A model keeps nothing between requests. What looks like a conversation is the application sending the whole conversation again each time, with the new message at the end.

**Why it matters here.**

- Limits and prices are counted in tokens, so "how much text do we send" is an engineering decision (section 5.4).
- An identifier cut into `3`, `8`, `0`, `0` looks like every other number. This is one reason vector search is weak on exact identifiers (sections 2.3 and 3.1).

**In this repository.** `triage/chunking.py` fills a context of a fixed size and measures what fits (experiment 11). `triage/tracing.py` adds up the tokens of every model call.

**Check yourself.** Why can you not paste the whole knowledge base into every prompt? What exactly is re-sent on the tenth turn of a conversation?

### 1.2 How a model produces text: probabilities, temperature, top-p

**In one sentence.** A model writes one token at a time by picking from a probability distribution, and two settings control how adventurous the pick is.

**How it works.** At each step the model gives every token in its vocabulary a score. The scores are turned into probabilities, one token is picked, it is added to the text, and the step repeats.

*Temperature* divides the scores before they become probabilities. Take three candidate tokens with scores 2.0, 1.0 and 0.1:

| Temperature | Probabilities | Effect |
|---|---|---|
| 1.0 | 0.66, 0.24, 0.10 | the model's own distribution |
| 0.5 | 0.86, 0.12, 0.02 | sharper: the favourite wins more often |
| 2.0 | 0.50, 0.30, 0.19 | flatter: unlikely tokens get picked more |

At temperature 0 the most likely token is always chosen, so the same input gives the same output as far as the service allows.

*Top-p* removes the unlikely tail before picking: keep the most likely tokens until their probabilities add up to p, and pick among those. With the first row above and p = 0.9, the first two tokens are kept (0.66 + 0.24) and rescaled to 0.73 and 0.27. The third can no longer be picked.

**Why it matters here.** Triage is not creative writing. For extraction, classification and tool use a low temperature is the usual choice, and an evaluation is easier to repeat with it. This repository leaves the temperature at the model's default, because some models do not accept the setting.

**Check yourself.** What happens to the three probabilities as the temperature goes towards 0? Why is a low temperature not a cure for hallucination?

### 1.3 Hallucination and grounding

**In one sentence.** A model writes the most plausible continuation, plausible is not the same as true, and grounding is the set of measures that tie its answer to evidence.

**How it works.** Nothing inside a model checks its text against a source of truth. When it lacks a fact it still produces fluent text, because fluent text is what it was trained to produce. That is a hallucination.

Grounding is done in layers:

1. Put the facts in the context (retrieval, part 2).
2. Tell the model to answer only from them and to cite what it used.
3. Check in code that every citation exists.
4. Decline to answer when the evidence is weak (section 3.2).
5. Measure how often answers are supported by their evidence (section 5.3).

**In this repository.** Layer 2 is the grounding rule in `triage/prompts.py`. Layer 3 is `grounding_problems` in `triage/agent.py`: every incident or guide id in the report must exist and be visible to the user. Layer 5 is `triage/judge.py`.

**A limit to remember.** Checking that an id exists proves the citation is real. It does not prove that the claim follows from the cited document. That gap is what the judge is for.

**Check yourself.** Which of the five layers are enforced by code and which rely on the model's cooperation?

### 1.4 Prompting

**In one sentence.** A prompt is the specification the model works from, so it is written, versioned and tested like code.

**How it works.** A request has three kinds of text: the system prompt (instructions that hold for the whole conversation), the user's message, and whatever tools return. A prompt that works in production usually contains:

1. **Role and audience.** Who the model is working for.
2. **The task and its steps.** For an agent: which tools to use, in what order.
3. **An output contract.** The exact shape of the answer, so code can validate it.
4. **Rules for uncertainty.** What to do when a tool fails or the evidence is thin.
5. **A wall between data and instructions.** Text from tools is evidence, never orders.

A sixth technique, few-shot examples (showing one to three worked input and output pairs), is not used here; the output contract does that job.

**In this repository.** `triage/prompts.py` holds two versions. `v1_minimal` has the task and the contract. `v2_grounded` has all five. `eval-agent --prompt` runs either one on the same incidents. No results are shipped, because they depend on the model.

**A mistake to avoid.** Adjusting a prompt until it does well on the same incidents you report on. That is fitting to the test, exactly as with any other tuned setting (section 5.1).

**Check yourself.** Why is "be careful and accurate" a weak instruction and "cite only ids returned by the tools" a strong one?

### 1.5 Where knowledge can live: prompt, retrieval, fine-tuning

**In one sentence.** A system can know something because it is written in the prompt, because it is looked up at question time, or because it was trained into the weights, and the three differ most in how you update them.

| | In the prompt | Retrieval (RAG) | Fine-tuning |
|---|---|---|---|
| Where the knowledge is | text sent with every request | an index searched per question | the model's weights |
| How to update it | edit the prompt | add a document | train again |
| Good for | a few fixed rules | large or changing facts, answers that need a source | style, format, a narrow skill |
| Can cite a source | not applicable | yes | no |
| Main cost | tokens on every request | the index, plus tokens for what is retrieved | a training run and hosting the result |

Fine-tuning changes how a model behaves more reliably than it teaches new facts. A common summary: retrieve for what to know, fine-tune for how to answer. LoRA is a cheaper way to fine-tune in which the original weights stay frozen and a small set of added weights is trained. The three approaches are combined in practice.

**In this repository.** Nothing is fine-tuned. Experiment 12 makes the update question measurable with a stand-in: a small classifier, whose knowledge is in its weights, against a retrieval index (`triage/knowledge.py`).

**What the experiment showed.** Built from the same incidents, the two score the same within chance. When newly resolved incidents arrive, the index takes them by appending and the classifier only by retraining; a classifier that is not retrained does not improve at all. When a completely new kind of incident appears, a classifier that is not retrained can never name it, and with one to three examples the nearest-neighbour lookup recognises it more often than the retrained classifier. With ten examples they are level.

**Check yourself.** Your knowledge base changes every day and answers need a source. Which approach, and why not the other two?

---

## Part 2: Retrieval

### 2.1 Retrieval-augmented generation, step by step

**In one sentence.** Instead of asking a model what it remembers, look up the relevant documents first and ask it to answer from them.

| Step | What happens | Where |
|---|---|---|
| Index | Documents are prepared for search once | `triage/store.py` |
| Query | The question is turned into search text | `incident_text` in `triage/retrieval.py` |
| Retrieve | Every document gets a score; the best few are kept | `triage/retrieval.py` |
| Re-rank (optional) | A slower scorer reorders the best few | `triage/rerank.py` |
| Assemble | The kept text is packed into the limited context | `triage/chunking.py`, `triage/plugins.py` |
| Generate | The model writes an answer from that context | `triage/agent.py` |
| Check | Format, citations, confidence | `triage/agent.py`, `triage/guardrails.py` |
| Approve | A person accepts or rejects | `approval_gate` in `triage/agent.py` |

If the right document is not in the context, no model can use it. That is why most of the experiments here are about retrieval, and why none of the thirteen needs a language model to run.

**Check yourself.** A RAG answer is wrong. Name three different steps where the fault could lie and how you would tell them apart.

### 2.2 Lexical search: BM25 and TF-IDF

**In one sentence.** Score a document by the words it shares with the query, counting rare words more than common ones.

**How it works.** Both methods rest on two observations. A word that appears in few documents (a certificate name) tells you more than a word that appears in most of them ("error"); that is the *inverse document frequency*. And a word that appears several times in a document matters more, but with diminishing returns. BM25 adds a correction for document length, so that long documents do not win only by containing more words.

**Strength and weakness.** Lexical search is exact: if the query contains `kid-3800` and one document does too, that document is found. It is blind to meaning: "sign in" and "log in" share one word.

**In this repository.** `BM25Index` writes the formula out in full; `TfidfIndex` uses scikit-learn. The tokenizer keeps identifiers whole on purpose.

**What the experiment showed.** On this data TF-IDF is the best single ranker for past incidents (experiment 1), ahead of BM25 and well ahead of both dense methods tried.

**Check yourself.** Why does a rare word get a higher weight? What would happen to `kid-3800` with a tokenizer that splits on every hyphen?

### 2.3 Embeddings and dense search

**In one sentence.** Turn every text into a vector so that similar meanings point in similar directions, then search by direction instead of by shared words.

**How it works.** An embedding model maps a text to a few hundred numbers. Similarity between two texts is the cosine of the angle between their vectors. Because the model was trained on a very large amount of text, "sign in" and "log in" land close together although they share only one word.

Three kinds appear in this repository:

| Kind | How the vector is made | Here |
|---|---|---|
| LSA | Compress word-count vectors learned from this corpus only | `LsaIndex` |
| Static pre-trained | One fixed vector per token, averaged over the text; a word's vector ignores its neighbours | `wordllama` backend |
| Contextual pre-trained | A transformer reads the whole text, so a word's vector depends on the sentence | `fastembed` and `openai` backends |

A model that embeds the query and the document separately is called a bi-encoder. Document vectors can be computed once and stored, which is what makes search over millions of documents possible.

**The weakness.** A fixed-size vector cannot keep thousands of distinct identifiers apart, and identifiers are cut into small tokens anyway (section 1.1). Two incidents about different expired certificates get almost the same vector.

**In this repository.** `triage/embeddings.py` puts the three backends behind one interface with a disk cache. Experiment 13 (`embed-experiments`) compares a pre-trained model with the lexical rankers.

**What the experiment showed.** With the static pre-trained model that was run here, embeddings did not beat TF-IDF: clearly behind on past incidents, level on guides, and behind on thin queries. Contextual models were not run, so this says nothing about them. The interface is there so that the same experiment can be repeated with one.

**Check yourself.** Why is "embeddings understand meaning, so they are better" not a safe assumption for incident data? What is the difference between a static and a contextual embedding?

### 2.4 Hybrid search and rank fusion

**In one sentence.** Run a lexical and a dense search and merge the two ranked lists, hoping to get the strengths of both.

**How it works.** Scores from different rankers cannot be added: BM25 scores are unbounded, cosines lie between -1 and 1. Reciprocal rank fusion sidesteps this by using positions only. Each ranker gives a document `1 / (60 + rank)`, and the contributions are added.

Worked example: a document ranked 1st by one ranker and 3rd by the other gets 1/61 + 1/63 = 0.03227. A document ranked 2nd by both gets 2/62 = 0.03226. Agreement between rankers counts about as much as one first place.

**The catch.** Every ranker gets the same vote. If one of them is clearly weaker, its vote pulls good results down.

**What the experiments showed.** On past incidents, fusing BM25 with LSA is worse than BM25 alone (experiment 1), and fusing TF-IDF with the pre-trained model is worse than TF-IDF alone (experiment 13). Hybrid is not automatically better; measure each ranker before combining them.

**In this repository.** `RankFusion` in `triage/retrieval.py` fuses any rankers; `HybridIndex` is BM25 plus LSA.

**Check yourself.** Why does rank fusion not need the scores to be on the same scale? When does fusion hurt?

### 2.5 Re-ranking

**In one sentence.** Let a fast method collect candidates and a slower, more accurate one put them in order.

**How it works.** Stage one aims at recall: get the right document into a pool of a few dozen. Stage two aims at precision: look closely at each candidate. The usual stage-two model is a cross-encoder, which reads the query and one candidate together, so every word of one can be compared with every word of the other. It is too slow to run over a whole collection and cannot precompute anything, which is exactly why it comes second.

*Pool recall* is the share of queries for which the pool contains a right answer. It is the ceiling for stage two.

**In this repository.** `triage/rerank.py` pools the top 20 of three rankers and re-orders them with a logistic regression over eight signals, trained on the dev incidents. `triage/embeddings.py` has the interface for a real cross-encoder.

**What the experiment showed.** The re-ranker scores higher than the best single ranker, but the paired test says the lead is within chance on this sample (experiment 5). It was therefore not adopted as the default.

**Check yourself.** Why not use the cross-encoder for stage one? What does it mean if pool recall is 80%?

### 2.6 Chunking

**In one sentence.** Long documents are cut into pieces before indexing, and how they are cut decides what the model gets to read.

**How it works.** The model's context is limited (section 1.1), so only a few pieces can be sent. Cut too coarsely and most of the context is about something else. Cut too finely and the answer is split across pieces, or sits next to the piece that matched.

| Strategy | Idea | Typical failure |
|---|---|---|
| No chunking | Send the whole document | Does not fit; what gets cut off is arbitrary |
| Fixed windows | Every N words | Boundaries fall in the middle of an answer |
| Overlapping windows | Windows share some words with their neighbours | More chunks compete for the same budget |
| Neighbour expansion | Match a small window, return it with the ones around it | Still blind to where a topic starts and ends |
| Structure-aware | Cut at headings | Needs documents that have structure |
| Small-to-big | Match a small section, return its whole parent | Parent may be large |

**In this repository.** `triage/chunking.py` glues the 15 short guides into three long handbooks and cuts them in each of these ways. Experiment 11 fills a context of a fixed number of words and checks whether the complete fix of the right guide is inside.

**What the experiment showed.** Sending a whole handbook and using tiny windows both fail most of the time. Cutting at headings is best. The piece that matches an incident (symptoms, log lines) is usually not the piece that holds the fix, so returning a matched section alone does poorly, and returning its whole guide more than doubles the result. Adding neighbours to small windows helps a lot. Overlap did not help at an equal word budget when the window fits the budget.

**Check yourself.** An answer exists in your documents but the model says it cannot find it. Give two chunking explanations. Why does "the chunk that matches is not the chunk that answers" happen?

### 2.7 What goes into the query

**In one sentence.** The text you search with matters more than the search method.

**In this repository.** Experiment 2 keeps the ranker fixed and changes only the query: the alert title, then title and summary, then title, summary and log lines.

**What the experiment showed.** Adding the summary and the log lines moves the right guide to first place about three times as often as the title alone. No change of ranking method in experiment 1 moves anything that much.

**Check yourself.** Before trying a better embedding model, what would you check first?

### 2.8 Vector indexes and approximate search

**In one sentence.** A vector database avoids comparing the query with every stored vector, and pays for the speed with missed neighbours.

**How it works.** Exact search does one comparison per stored vector. An inverted-file (IVF) index clusters the vectors once and, at query time, opens only the few clusters nearest the query. Graph indexes such as HNSW reach the same goal by walking a graph of neighbours. Every such index has a setting that trades speed for recall: how many clusters to open, how far to walk.

The thing to measure is *recall against exact search*: of the true top five, how many did the index return? A missed neighbour produces no error and no warning.

**In this repository.** `triage/ann.py` is a small IVF index. Experiment 7 measures recall on LSA vectors and experiment 13 on pre-trained embeddings.

**What the experiments showed.** Opening one of 16 clusters looks at a small share of the vectors and returns about two thirds of the true top five; recall returns as more clusters are opened. Experiment 7 also contains a trap: on this synthetic data accuracy rises as recall falls, because the clusters happen to line up with root causes. That is a property of the data, which is why recall is the number to watch.

**Check yourself.** Your vector search got faster after a configuration change and nobody complained. What would you measure before trusting it?

### 2.9 Graph retrieval

**In one sentence.** Store the links between things (incident, service, artifact, cause, guide) and follow them, to connect evidence that shares no words.

**How it works.** The new incident is attached to the graph through what is known about it. Personalized PageRank then spreads that evidence: a walker steps from node to neighbouring node and keeps jumping back to the starting points, so nodes close to the evidence are visited most. The root cause visited most is the prediction, and the path to it is an explanation a person can read.

**In this repository.** `triage/graph.py`; `triage INC-T-0074 --explain` prints the paths.

**What the experiment showed.** The graph does not beat a plain vote among neighbours by more than chance, and without text search it is right less than half the time (experiment 6). It is kept for the explanation, not for accuracy.

**What this is not.** Microsoft's GraphRAG builds its graph by having a language model extract entities and then summarises groups of them. The graph here is built by hand from structured fields.

**Check yourself.** What does the graph add that the vote does not? Why was it not made the default?

### 2.10 Filtering and access control in retrieval

**In one sentence.** Decide what a user may see before ranking, not after.

**How it works.** Filtering after ranking (take the top ten, then drop the forbidden ones) is easy to build and has two problems. The result page can be nearly empty, because the best matches were the forbidden ones. And anything computed from the full ranking, such as a predicted cause, was still decided by documents the user may not see.

**In this repository.** `KnowledgeBase.for_user` in `triage/store.py` builds the indexes from visible documents only. Experiment 9 compares the two placements for a user outside the identity team.

**What the experiment showed.** Filtering before ranking returns a full page and no restricted document. Filtering after ranking leaves fewer than two of ten results on the incidents concerned, none at all for about half of them, and a predicted cause that came from restricted documents every time. Trimming has its own cost: that user gets a wrong best guess on those incidents, and for about a quarter of them the guess is confident enough to pass the abstention rule. The report therefore states that part of the knowledge base was not searched.

**Check yourself.** Name the two problems of filtering after ranking. What is the cost of filtering before?

---

## Part 3: Decisions and safety

### 3.1 From a ranked list to a decision

**In one sentence.** Search returns evidence; simple, explainable rules turn it into an answer.

- **Root cause: a vote.** The cause most of the five nearest incidents share. No model is trained; the labelled examples are the model (k-nearest neighbours).
- **Owner: structure first.** Some causes always go to one team, others to whoever owns the service. Predicting the cause and then applying the routing rule beats voting on the owner directly (experiment 3). The rule is the one the data generator used, so this shows the value of structure, not that the rule can be learned.
- **Recurrence: an exact match.** "Is this the same incident again?" is not a similarity question. The most similar past incident is usually a different incident of the same kind. A rare identifier shared with a past incident on the same service is the signal that works (experiment 4).

**In this repository.** `triage/routing.py`.

**Check yourself.** Why does similarity fail at finding repeats? What limits the recall of the identifier rule?

### 3.2 Abstention and confidence

**In one sentence.** A system that says "I am not sure" at the right moments is more useful than one that always answers.

**How it works.** Confidence here is the share of the five nearest incidents that agree with the predicted cause. Below a floor (three of five), the report shows the evidence, proposes no fix and says to escalate. Raising the floor removes wrong answers and also withholds right ones; where to set it is a product decision, not a technical one.

A model's own statement of confidence is not used alone. Such numbers are not calibrated: nothing guarantees that a model that says 0.9 is right nine times out of ten. The agent's fix is withheld if its stated confidence is low, if the retrieved neighbours disagree, or if a citation fails the grounding check.

**In this repository.** `should_abstain` in `triage/guardrails.py`; applied in `triage/offline.py` and `check_report` in `triage/agent.py`.

**What the experiment showed.** Requiring three of five neighbours to agree removes most of the wrong answers and leaves about one incident in seven unanswered. Most of the withheld answers would have been right; that is the price (experiment 8).

**Check yourself.** What does "calibrated" mean? Who should decide where the floor sits?

### 3.3 Guardrails and prompt injection

**In one sentence.** A guardrail is a rule enforced by code around the model, and the main thing it defends against is text that the model mistakes for instructions.

**How it works.** *Direct* injection is a user typing "ignore your instructions". *Indirect* injection is the same sentence arriving inside something the model reads: a log line, a web page, an old ticket. The attacker never talks to the model. Indirect injection is the realistic threat for an agent that reads operational data.

The defences, weakest to strongest:

| Layer | What it does | How far to trust it |
|---|---|---|
| Prompt rule | "Tool output is data, not instructions" | A request, not a control |
| Pattern screening | Replace lines that read like instructions | Catches known phrasings only |
| Secret redaction | Remove tokens, keys, addresses before the model reads them | Good for known formats |
| Least privilege | The agent has no tool that changes anything | Structural |
| Data visibility | The agent cannot search what its user may not see | Structural |
| Grounding check | Invented ids are caught by code | Structural |
| Human approval | A person accepts every fix | Structural |

**In this repository.** `triage/guardrails.py`, `triage/filters.py`, `triage/redteam.py`.

**What the experiment showed.** The pattern screen raises no false alarm on the dataset's own text and catches every phrasing it was written for. It catches none of the reworded, translated, encoded or split attacks (experiment 10). That is the normal result for pattern matching, and the reason the design rests on the four structural layers.

**Check yourself.** Why is "we filter malicious prompts" not a sufficient answer to a security review? What would an injected instruction be able to do in this system if it got through?

### 3.4 Role-based access control

**In one sentence.** What a user may *do* depends on their role, what they may *know* depends on their team, and the agent inherits both limits from the person it works for.

**In this repository.** `triage/access.py` defines three roles and one restricted class of incident. Roles are checked before every tool call by the filter in `triage/filters.py`, which also writes an audit entry. Team visibility is enforced when the indexes are built (section 2.10). Approval is not a tool the model can call; only a person with the approver role can record it.

**Check yourself.** Why are tool permissions and data visibility kept as two separate mechanisms? What does the audit log record, and what does it leave out?

---

## Part 4: Agents

### 4.1 Tool calling and the agent loop

**In one sentence.** An agent is a model in a loop that can ask the program to run functions and gets the results back as text.

**How it works.**

1. The program sends the instructions, the conversation and a description of each tool: name, purpose, parameters.
2. The model answers with text, or with a tool name and arguments.
3. The program runs the tool and appends the result to the conversation.
4. Back to step 1, until the model answers with text or a round limit is reached.

The model never runs anything itself. Its arguments are input from an untrusted source and are validated like a web form. When an argument is wrong, the tool answers with an error the model can read, so it can correct itself on the next round instead of failing the whole run. The tool descriptions are part of the prompt, so they are written as carefully as the instructions.

The Model Context Protocol (MCP) is an open standard for offering tools to models through a common interface, so that one tool server can serve many applications. Semantic Kernel can load tools from an MCP server. This repository does not use it; its tools are ordinary Python functions in the same process.

**In this repository.** `triage/plugins.py` defines five read-only tools. `MAX_TOOL_ROUNDS` in `triage/agent.py` bounds the loop.

**Check yourself.** Who executes a tool call? Why must every tool in this system be read-only?

### 4.2 The Semantic Kernel pieces

| Piece | What it is | Here |
|---|---|---|
| Kernel | The container that holds services, plugins and filters | built in `open_session` |
| Plugin | A class whose marked methods become tools | `triage/plugins.py` |
| Function choice behaviour | Whether and how the model may call tools | `Auto`, at most eight rounds |
| Filter | Code wrapped around every tool call | `triage/filters.py` |
| Agent | A model plus instructions plus a kernel | `ChatCompletionAgent` |
| Thread | The messages of one conversation | kept in `Session.thread` |

One filter sees every tool call, which is what makes it a good place for permissions, cleaning and the audit log: no tool can forget them.

Two things learned from Semantic Kernel 1.48 while building this. A tool parameter named `service` collides with a name the kernel reserves and fails at call time; the routing tool's parameter is called `affected_service`. And plugins passed to the agent as a dictionary were not registered under the dictionary's keys, so they are added to an explicit kernel by name.

**Testing without a model.** `tests/fakes.py` is a chat client that replays a script. Semantic Kernel does everything else for real, so the tests cover tool dispatch, the filter, the thread, the checks and the approval gate. No language model is called in any test. Section 5.5 explains this and two further techniques.

**Check yourself.** Why put the permission check in a filter instead of inside each tool?

### 4.3 More than one agent

**In one sentence.** Give a second agent a different job, here "find what is wrong with this report", and let it send the work back.

**How it works.** The triage agent writes a draft. A reviewer with its own prompt, a fresh conversation and no tools reads the incident, the draft and the same tool results, and answers approve or revise. On revise, its reasons go back to the triage agent in the original conversation. The loop allows one revision. If the reviewer still objects, no fix is proposed and a person is asked to look.

Other patterns exist: sequential (each agent passes its output on), concurrent (several agents answer and a step merges the answers), group chat (a manager decides who speaks), handoff (an agent passes the conversation to a specialist). Semantic Kernel ships an orchestration class for each. AutoGen is a framework built around such conversations between agents. Microsoft has announced Agent Framework as the successor to both.

**The cost.** Every extra agent is extra model calls and extra latency, and two agents can agree on something wrong. Whether a reviewer earns its place is measured, not assumed: `eval-agent --review`.

**In this repository.** `triage/review.py`. Tested with two scripted models. No live results are shipped.

**Check yourself.** Why does the reviewer have no tools? What stops the two agents from sending work back and forth forever?

### 4.4 Memory

**In one sentence.** An agent's memory is either the conversation that is re-sent each turn, or something stored outside the model and looked up when needed.

- **Short-term: the thread.** Everything said so far, sent again on every request. It is limited by the context window, so long conversations have to be trimmed or summarised. Here the reviewer loop relies on it: a revision request goes to the same thread, so the triage agent still has its draft and its tool results.
- **Long-term: write-back.** When an incident is resolved, its report and confirmed cause are added to the index. The next similar incident finds it. This is retrieval used as memory.

**What the experiment showed.** Writing 180 resolved incidents back into the index raises root-cause accuracy, and the paired test says the gain is more than chance (experiment 12).

**Not built here.** Summarising long threads, and memory that persists between separate sessions of the triage agent. Section 4.5 covers that kind of memory for a different agent: the coding agent that works on this repository.

**Check yourself.** Where does the knowledge of a resolved incident go in this system, and how does the next incident benefit from it?

### 4.5 Context files for coding agents

**In one sentence.** A coding agent starts every session knowing nothing about the project, so a few short files that tell it what it would otherwise have to discover, or be told again, cost far fewer tokens than the discovery.

**The problem.** A coding agent is the loop of section 4.1 with tools that read files, search and run commands. Three facts from earlier sections decide what it costs:

- A model keeps nothing between requests, and a new session starts with an empty conversation (section 1.1).
- Everything the agent reads stays in the conversation and is sent again with every later call (section 5.4).
- The agent can only follow a rule it has seen. A rule that is not written down has to be guessed, and a wrong guess is paid for twice: once to do the work and once to redo it.

So without help, every session begins by exploring: list the folders, open the README, search for the test command, read a few modules to pick up the conventions. That is paid for again in each session, and what was read is carried through the rest of it.

**The files.** Each one moves knowledge from "found again every time" to "written down once". They differ in when they are read, and that decides what they cost.

| File | Read when | What it replaces | What it costs |
|---|---|---|---|
| Instruction file: `AGENTS.md` | Automatically, at the start of every session | Exploring to find commands and conventions; typing the same correction in every session | Its whole length with every request, whether it helps or not |
| Requirements: a PRD or a spec | When a task changes what the product does | Explaining the requirements again; building the wrong thing and redoing it | Nothing until it is opened |
| Plan or progress notes | At the start of a session that continues earlier work | Keeping one long conversation alive; working out again what is already done | Someone has to keep them current |
| Design notes, and a description at the top of each module | When the agent works on that part | Guessing why the code is the way it is, and undoing a deliberate choice | Nothing until it is opened |
| Scoped rules and skills | Only when a matching file or task comes up | Carrying rarely needed instructions in every request | They are specific to one tool |

`AGENTS.md` is an open convention: a plain Markdown file at the root of the repository, with no required structure, that many coding tools load before they start work. A singular variant, `AGENT.md`, also exists, and some tools have a file name of their own, such as `CLAUDE.md` for Claude Code. Which names a tool reads changes between versions, so check its documentation, keep one file as the source of truth and let any other file point to it.

A PRD (product requirements document) says what must be built, what is out of scope and how to tell that a requirement is met. It is written for people first. For an agent it does one more job: a requirement that names its check can be verified by running the check, instead of by a long exchange about what was meant.

**This is section 1.5 again.** The instruction file is knowledge in the prompt: always present and paid for with every request, so it has to be short. The PRD and the design notes are retrieval: the agent opens them when the task calls for it, so they can be long. Deciding which fact goes where is the decision every RAG system makes.

**Worked example 1: the instruction file.** Made-up numbers, as in section 5.4. A session takes 20 model calls. Without an instruction file, the first call opens three documents, 12,000 tokens in all, to find the test command and the rules. From then on they are part of the conversation and are sent with each of the other 19 calls: 12,000 x 19 = 228,000 input tokens. With a 500-token instruction file the same knowledge is sent with all 20 calls: 500 x 20 = 10,000 input tokens.

**Worked example 2: a hand-off note.** A task takes 40 model calls, and each call adds 1,000 tokens to the conversation. In one session the calls send 1,000, then 2,000, and so on up to 40,000 tokens: 820,000 in total. Split into two sessions of 20 calls, each sends 210,000, and a 500-token note about what is done and what is next, read at the start of the second session, adds 500 x 20 = 10,000: 430,000 in total. The total sent over a session grows with the square of its length, so two sessions of half the length send about half as much. The note is what makes the split possible. Without it the second session has to find out what the first one did.

**What the examples leave out.** Real agents search and read parts of files, not whole documents. Many tools shorten an old conversation themselves when the window fills up (compaction). The second session has to open again any file it needs. And providers bill a repeated beginning of a request at a reduced rate (prompt caching, section 5.4), so the difference in money is smaller than the difference in tokens. Two things are not reduced by any of this. The space taken in the context window is one. The other is the largest saving and is not in the arithmetic at all: the session that does not have to be thrown away because the agent built the wrong thing.

**How these files stop saving tokens.**

- **Too long.** The instruction file is paid for with every request of every session. A file ten times as long costs ten times as much, including on the many requests where none of it was needed. Tool documentation also warns that long instruction files are followed less reliably.
- **Stale.** An agent runs a wrong command with full confidence, fails, and then explores anyway. A stale file costs more than no file.
- **Duplicated.** A copy of the README doubles the tokens and gives two texts that can disagree.
- **Used as enforcement.** The file is context, not a control. The model usually follows it and sometimes does not. A rule that must hold needs code: a test, a hook, a check in the build. Here a test rebuilds the README's result table from the result files and fails if a number in it was typed by hand. This is section 3.3 again: a rule in a prompt is a request.

**What belongs in the instruction file.** Only what the agent needs in every session and would not find quickly in the code: the commands to install and test, the rules that are easy to break before noticing them (here: never edit a generated number by hand), and where to read more. Everything else belongs in a file that is opened on demand.

**In this repository.** `AGENTS.md` at the root holds the commands, the rules and pointers to the longer documents. `docs/PRD.md` lists the requirements, and each one names the tests that check it. `docs/DESIGN_NOTES.md` holds the reasons, and every module in `triage/` starts with a plain-language description. `tests/test_context_files.py` keeps the first two true: every command, path and test they name has to exist, and the conventions `AGENTS.md` states are checked against the code.

Measured here: `AGENTS.md` is under 400 words, and a test keeps it there. The three files an agent would otherwise open to learn the same things (`README.md`, `docs/DESIGN_NOTES.md` and `triage/cli.py`) are over 10,000 words together, more than 25 times as much. Words are counted because that needs no tokenizer.

Not measured here: no agent was run with and without these files, so the sizes are a measurement and the saving is an argument. Both files were written after the first version of the code, from rules the project already followed.

**Check yourself.** Why can a file that is sent with every request still cost less than letting the agent find the same facts itself? Which facts belong in the instruction file, and which in a document that is opened on demand? `AGENTS.md` says never to edit the results table by hand; what actually stops an agent from doing it? Why is a stale instruction file worse than none?

---

## Part 5: Evaluation and operations

### 5.1 Measuring retrieval

**In one sentence.** Decide what counts as a right result, run every query, and report where the first right result appears.

- **hit@k**: the share of queries with a right result in the first k. hit@1 asks whether the very first result was right.
- **MRR** (mean reciprocal rank): 1 for a right result at rank 1, 1/2 at rank 2, 1/3 at rank 3, averaged.
- **Precision and recall**, for yes/no decisions such as "is this a repeat": of what was flagged, how much was right; of what should have been flagged, how much was.

**Dev and eval.** The 360 new incidents are split in two halves. Every choice (which method, which threshold, which chunk size) is made on the dev half; every reported number comes from the eval half. Choosing and measuring on the same incidents makes every method look better than it is, because some of the choice is fitted to luck.

**Baselines.** Every method is reported next to something trivial, such as "always the team that owns the service". A method that cannot beat the trivial answer is not worth its complexity.

**In this repository.** `triage/metrics.py`, `triage/experiments.py`.

**Check yourself.** Why are there two halves? What is the baseline for owner routing, and why report it?

### 5.2 Is the difference real?

**In one sentence.** On a small test set a difference of a few points can be luck, and there are two cheap ways to check.

**Confidence interval.** A rate measured on 180 incidents would come out a little different on another 180. The bootstrap estimates by how much: resample the 180 outcomes many times and report the range that holds 95% of the resulting rates.

**Paired test.** When two methods run on the same incidents, most incidents tell you nothing, because both methods get them right. Only the disagreements matter. Count the incidents the new method fixed and the ones it broke, and ask how surprising that split would be if the two were equally good. That is the sign test.

Worked example: fixed 9, broke 4. If the methods were equal, each of the 13 disagreements would be a coin flip, and a split at least this uneven comes up 27% of the time. That is no evidence of a difference. Fixed 7, broke 0 comes up 1.6% of the time, which by the usual convention (below 5%) counts as a real difference.

**In this repository.** `bootstrap_ci` and `paired_comparison` in `triage/metrics.py`. The re-ranker and the graph both score higher than the simple pipeline and both fail this test, which is why neither is the default.

**Check yourself.** Method B scores three points higher than method A on 180 incidents. What two numbers do you ask for before believing it?

### 5.3 Evaluating a model's answers

**In one sentence.** Check by code whatever code can check, and use a second model only for what is left.

In order of trust:

1. **Format.** Does the answer parse, with every required field of the right type? (`parse_report`)
2. **Labels.** Is the cause the right one, the owner the right one? (plain comparison)
3. **Grounding.** Do the cited ids exist? (`grounding_problems`)
4. **Faithfulness.** Is each claim supported by the evidence? There is no code check for this, so a second model, the judge, is asked narrow yes/no questions: is the cause supported, is each fix step in the evidence, is the summary supported. The score is the share of "yes", computed by code.

**Who judges the judge.** A judge is a model and can be wrong. Its answers are compared with two checks that involve no model: a word-overlap test of each fix step against the evidence, and the label for the cause. A judge that disagrees with both most of the time is not measuring anything.

**The number that matters most.** "Wrong fix proposed": a wrong cause with a fix on the table. Accuracy treats all errors alike; this one is the error that costs an engineer time, and the one abstention exists to stop.

**Not every failure is a result.** An answer in the wrong format is a result about the model, and it is counted. A call the service refused, because of a wrong key or an exhausted quota, is not. Counting it would record an outage as the model getting incidents wrong. The evaluation stops instead and saves nothing.

**In this repository.** `triage/judge.py`, `triage/evaluate_agent.py`. Run with `eval-agent --judge`. No results are shipped.

**Check yourself.** Why is the judge asked yes/no questions instead of for a score from 1 to 10? What is the judge's verdict compared with? Why must a failed API call not be counted as a wrong answer?

### 5.4 Cost, latency, tracing and caching

**In one sentence.** A model call costs money per token and takes seconds, so a production system records every step and avoids paying twice.

**Where the tokens go.** Input tokens (everything sent) and output tokens (what the model writes) are priced separately. In a tool-calling loop the whole conversation is sent again on every round. An illustration with made-up numbers: a first request of 1,000 tokens, and each tool round adding 600 tokens of call and result. Four model calls then send 1,000, 1,600, 2,200 and 2,800 tokens: 7,600 in total, although the conversation never held more than 2,800. Tool results that are larger than they need to be are paid for again on every later round.

**Latency** is reported as a median and a high percentile, not as an average. A few very slow requests hardly move an average and are exactly what users notice.

**Tracing** is recording each step of a request with its duration. `triage INC-T-0074 --trace` shows the steps of the deterministic pipeline; the agent's audit log records every tool call with its duration and the size of what it returned.

**Caching** is not computing the same thing twice. The same text always has the same embedding, so `CachedEmbedder` stores vectors on disk and a second run makes no call at all.

**Prompt caching** is the provider's version of the same idea. The provider keeps the processed form of the beginning of a request, and when the next request starts with exactly the same text it bills those tokens at a reduced rate and answers sooner. Only an unchanged beginning counts: one changed character early in the request makes everything after it new. The size of the discount, the shortest text that qualifies, how long the cache lives and whether the request has to mark what to cache differ by provider and change often. The habit it rewards is the same everywhere: stable content first (instructions, tool descriptions), changing content last.

**In this repository.** `triage/tracing.py`; `python -m triage.cli bench` prints the latency of every retrieval method on your machine. Timings are printed, not stored, because they belong to the machine. Token counts come from the API's own usage report. Prices are read from `.env` and never written into the code, because they change. Prompt caching is neither set up nor measured here: the usage total does not separate cached tokens, so the cost estimate takes no account of cache pricing.

**Check yourself.** Why do input tokens grow with every tool call? Why is the 95th percentile more useful than the average? Why does a timestamp at the top of a prompt make every request more expensive?

### 5.5 Testing code that calls a model

**In one sentence.** Replace the model with something predictable, at the level that matches what you want to check, and know what each replacement cannot show.

**How it works.** A model is slow, costs money and does not give the same answer twice, so it cannot sit inside a test suite. A *test double* stands in for it. Where the cut is made decides what still runs for real:

| Level | What is replaced | What still runs for real | What it cannot show |
|---|---|---|---|
| Scripted model | The model, inside the framework | Tools, filter, conversation thread, checks | Whether the request to the API is well-formed |
| Stand-in for the API | The network under the real connector | Building the request, parsing the response, token usage, API errors | Connection handling |
| Local server | Only the far end of the connection | All of the above, over a real socket | How a model behaves |
| Real model | Nothing | Everything | Nothing, but slowly, at a price, and differently each time |

A scripted model is also the place to rehearse misbehaviour, because a real model does each of these sooner or later: a wrong argument, several tools in one turn, an answer wrapped in a code fence, a value of the wrong type.

**In this repository.** `tests/fakes.py` is the scripted model. `tests/test_real_connector.py` keeps the real OpenAI connector and answers its HTTP requests from a function, which lets a test read every request exactly as it would leave the machine. One test in `tests/test_embeddings.py` starts a local HTTP server and lets the API embedding backend talk to it over a real connection.

**What they found.** Rehearsing misbehaviour with the scripted model found answers that crashed the grounding check, because a value had the wrong type; the schema check now rejects those. The local server found a defect the first two levels could not show, since they open no connections: the embedding backend failed on every second call. It started a new event loop for each call, while the client's open connection belonged to the loop of the call before.

**What none of them shows.** How a real model behaves: whether it picks the right tools, keeps to the contract and names the right cause. Only a real run answers that, which is what `eval-agent` is for.

**Check yourself.** A test with a scripted model passes. Name two things that can still be wrong when a real model is connected. Why did the event-loop defect not show with a stand-in for the API?

---

## Glossary

| Term | Meaning |
|---|---|
| Abstention | Declining to answer when confidence is below a set floor |
| Agent | A model in a loop that can call tools |
| ANN | Approximate nearest-neighbour search: fast vector search that may miss neighbours |
| Bi-encoder | A model that embeds query and document separately; fast, precomputable |
| BM25 | A lexical ranking formula: rare words count more, repeats saturate, length is normalised |
| Chunk | A piece of a long document, indexed on its own |
| Compaction | Replacing the older part of a long conversation with a summary so that it fits the context window |
| Context file | A file a coding agent reads to learn about a project; an instruction file such as `AGENTS.md` is loaded at the start of every session |
| Context window | The most tokens a model accepts in one request, input and output together |
| Cosine similarity | Similarity of two vectors by the angle between them |
| Cross-encoder | A model that reads query and document together; accurate, slow, used for re-ranking |
| Dev and eval split | Choices are made on one half of the test data and reported on the other |
| Embedding | A vector that represents the meaning of a text |
| Faithfulness | Whether an answer says only what its evidence supports |
| Few-shot | Showing the model a few worked examples in the prompt |
| Filter (Semantic Kernel) | Code that wraps every tool call |
| Fine-tuning | Training a model further so that knowledge or behaviour moves into its weights |
| Grounding | Tying an answer to evidence: retrieve, cite, verify |
| Guardrail | A rule enforced by code around the model |
| Hallucination | Fluent text that is not supported by any source |
| hit@k | Share of queries with a right result in the first k |
| Hybrid search | Combining lexical and dense search |
| IVF | Inverted-file index: cluster the vectors, search only the nearest clusters |
| Judge | A second model used to grade answers |
| Lexical search | Search by shared words |
| LoRA | Fine-tuning that trains a small set of added weights and keeps the original ones frozen |
| MRR | Mean reciprocal rank: average of 1 / rank of the first right result |
| Plugin | A group of tools in Semantic Kernel |
| PRD | Product requirements document: what must be built, what is out of scope, and how to tell that a requirement is met |
| Prompt caching | A provider billing the unchanged beginning of a request at a reduced rate |
| Prompt injection | Text that makes a model treat data as instructions; indirect when it arrives through tool output |
| RAG | Retrieval-augmented generation: look up documents, then answer from them |
| RBAC | Role-based access control |
| Recall (of an index) | Share of the true nearest neighbours that an approximate search returns |
| Re-ranking | A second, more accurate scoring pass over a small candidate pool |
| RRF | Reciprocal rank fusion: merge rankings by adding 1 / (60 + rank) |
| Sign test | A test of whether two paired methods differ, using only the cases where they disagree |
| Temperature | A setting that sharpens or flattens the probabilities a model picks from |
| Test double | A predictable stand-in for a real dependency in a test: here a scripted model, a fake network, a local server |
| TF-IDF | Word weights that are high for words frequent in a document and rare in the collection |
| Thread | The messages of one conversation with an agent |
| Token | A piece of a word; the unit models read, write and are billed in |
| Tool calling | A model asking the program to run a function |
| Top-p | Picking only among the most likely tokens whose probabilities add up to p |
| Trace | The recorded steps of one request, with durations |
| Write-back | Adding resolved cases to the index so that later questions find them |
