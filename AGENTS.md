# AGENTS.md

Instructions for coding agents that work in this repository. People should start with `README.md`.

## Setup and checks

- Python 3.11 or newer. `pip install -r requirements.txt` covers experiments 1-12 and most tests.
- `requirements-agent.txt` adds the LLM agent and its tests; `requirements-embeddings.txt` adds experiment 13; `requirements-ui.txt` adds the demo page and its tests.
- Before you call a change finished, run `python -m pytest -q`. It needs no API key and no model.

## Commands

- `python -m triage.cli triage INC-T-0074`: triage one incident without a model.
- `python -m triage.cli experiments`: re-run experiments 1-12 and rewrite `results/` and the README table.
- `python -m triage.cli embed-experiments`: experiment 13.
- `python -m triage.cli gen-data`: regenerate the dataset. The same seed gives the same bytes.
- `streamlit run app.py`: the demo page. It calls no model.

## Rules

- A result quoted in `README.md` or `docs/` comes from a file in `results/`. To change one, change the code and re-run the command. Never edit a result, or anything between `<!-- ...:start -->` and `<!-- ...:end -->`, by hand.
- Methods and thresholds are chosen on the dev half of the test incidents. The eval half is for reporting only.
- Nothing is reported as run that was not run. A model call that failed is not a result.
- Synthetic data only: no employer or internal system names, no real incidents, no keys. `.env` is never committed.
- Tests never call a real model or the internet. Use `tests/fakes.py` or the stand-in in `tests/test_real_connector.py`.
- `app.py` only draws. Whatever the page shows is worked out in `triage/demo.py`, by the code the command line uses, and tested there.
- Python lines stay within 120 characters. Files are plain ASCII.

## Where things are

- `triage/`: one module per idea. Each starts with a plain-language description; `triage/cli.py` holds every command.
- `docs/PRD.md`: what the project must do and which test checks each requirement. Read it before you change behaviour.
- `docs/DESIGN_NOTES.md`: why each part is built the way it is. Read the section for the module you are changing.
- `docs/CONCEPTS.md`: the ideas, written for people. You rarely need it.
