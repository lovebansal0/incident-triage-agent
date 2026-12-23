# Product requirements: Incident Triage Agent

What this project must do, what it deliberately does not do, and which test checks each requirement.

This page was written after the first version, from rules the code already followed. Its purpose is to give anyone who changes the project, a person or a coding agent, one page to check the change against, instead of inferring the rules from the code.

## Problem

An engineer on call who opens a new incident needs four answers quickly: has this happened before, what is the likely cause, which team owns it, and what is the documented fix. The answers are in past incidents and troubleshooting guides. Finding them is a retrieval problem, and acting on a wrong answer is costly, so the system also has to know when not to answer.

## Users

- **The engineer on call** reads the triage report and approves or rejects the proposed fix.
- **The reader** uses the experiments and the guides to learn how retrieval and agents behave.

## Goals

1. Triage one incident from past incidents and guides: similar incidents, probable cause, owning team, whether it repeats an earlier incident, and a proposed fix.
2. Measure every design choice instead of asserting it, on data anyone can regenerate.
3. Let an LLM agent do the same triage through tools, inside access control, guardrails and human approval.
4. Show one incident on a screen, for explaining the project to someone, without the screen becoming a second implementation.

## Not goals

- A production service. Nothing is deployed, and there is no database, no sign-in and no real incident data. The demo page runs on your own machine, takes the acting user from a list and stores nothing.
- Claims about real incidents. Every number describes the synthetic benchmark.
- Fine-tuning a language model, or results for a model that was not run.

## Requirements

| # | Requirement | Checked by |
|---|---|---|
| R1 | The result tables in the README are generated from the committed result files, and the sentences that interpret them agree with the numbers | `tests/test_experiments.py::test_results_file_and_readme_table_are_generated_from_the_committed_results`, `tests/test_experiments.py::test_what_the_readme_says_in_words_is_what_the_numbers_say` |
| R2 | The same seed gives the same dataset, and the same code gives the same results | `tests/test_readme.py::test_committed_dataset_is_what_the_generator_writes`, `tests/test_experiments.py::test_committed_results_are_reproducible` |
| R3 | Methods and thresholds are chosen on the dev half of the test incidents; the eval half only reports | `tests/test_experiments.py::test_code_defaults_are_the_choices_made_on_the_dev_split` |
| R4 | A user never receives a document outside what their team may see, through search or through a tool | `tests/test_guardrails_and_access.py::test_visibility_depends_on_team_not_role`, `tests/test_agent.py::test_restricted_incidents_never_reach_an_unauthorised_user` |
| R5 | A role can call only the tools it is allowed, and every call is recorded | `tests/test_agent.py::test_role_without_permission_is_denied_and_audited` |
| R6 | Secrets in a known format and injected instructions in a known phrasing are removed from tool output before the model sees it. Rewordings get past the patterns; that limit is measured (experiment 10) and kept visible, not denied | `tests/test_agent.py::test_instructions_and_secrets_in_logs_never_reach_the_model`, `tests/test_real_connector.py::test_a_secret_or_an_instruction_in_a_log_line_never_leaves_the_process`, `tests/test_guardrails_and_access.py::test_reworded_attacks_get_past_the_patterns` |
| R7 | No fix is proposed when confidence is low, when the answer cites something that does not exist for this user, when similar incidents disagree, or when a reviewer's objections stand | `tests/test_agent.py::test_low_confidence_means_no_fix_is_proposed`, `tests/test_agent.py::test_citing_something_the_user_cannot_see_is_a_grounding_problem`, `tests/test_agent.py::test_a_confident_model_is_overruled_when_the_similar_incidents_disagree`, `tests/test_review_and_judge.py::test_objections_that_survive_the_revision_budget_withhold_the_fix` |
| R8 | Only a person with the approver role can approve a fix | `tests/test_agent.py::test_only_an_approver_can_approve` |
| R9 | A model answer that breaks the output contract is counted as malformed; a model call that failed is never counted as an answer | `tests/test_agent.py::test_evaluation_harness_runs_without_a_model_and_counts_malformed_answers`, `tests/test_agent.py::test_a_failed_call_to_the_model_service_ends_the_evaluation_and_saves_nothing` |
| R10 | Nothing is reported as run that was not run | `tests/test_readme.py::test_agent_table_matches_the_result_files_and_claims_nothing_that_was_not_run` |
| R11 | The demo page shows the report the command line prints for the same incident and user, uses nothing from the project except what `triage/demo.py` defines, and says on the page that the data is synthetic and that no model is called | `tests/test_demo.py::test_the_page_data_is_what_the_command_line_reports`, `tests/test_demo.py::test_the_page_draws_and_computes_nothing`, `tests/test_app.py::test_the_page_opens_and_says_what_it_is`, `tests/test_app.py::test_the_page_draws_the_report_the_command_line_prints` |

## Constraints

- Experiments 1 to 12 and the tests run without an API key, a model or an internet connection.
- The core depends only on numpy and scikit-learn. The agent, the embedding model and the demo page are optional installs.
- Synthetic data only.

## Open questions

- Does the agent beat the deterministic pipeline on a real model? `python -m triage.cli eval-agent` answers it.
- How does a transformer embedding model compare with the static one that was run? `python -m triage.cli embed-experiments --backend fastembed` answers it.
- Should the demo page record an approval? It shows who may approve and has no button. The check and the gate exist in `triage/access.py` and `triage/agent.py`; the gate is wired to the agent's command only.
