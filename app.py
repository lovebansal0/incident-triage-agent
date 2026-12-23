"""The demo page. Run it with:  streamlit run app.py   (after pip install -r requirements-ui.txt)

This file only draws. Every value on the page comes from triage/demo.py, which calls the
same code as `python -m triage.cli triage`, so the page cannot show something the command
line would not print. No language model is called, and the page says so at the top.

Streamlit runs this whole file again, top to bottom, each time a control changes. That is
why there are no callbacks: each picker returns its current value and the rest follows.
"""
from pathlib import Path

import streamlit as st

from triage import demo

DATA = Path(__file__).resolve().parent / "data"       # next to this file, wherever the command is run from


@st.cache_resource
def knowledge_base():
    """Load the dataset and build the indexes once per server, not once per click."""
    return demo.load(DATA)


st.set_page_config(page_title="Incident triage demo", layout="wide")
kb = knowledge_base()

st.title("Incident triage demo")
st.info(f"{demo.DATA_NOTE} {demo.MODE}")
st.caption(demo.TRY_THESE)

# --- Who is asking. The team decides what is searched; the role decides what is allowed. ---
with st.sidebar:
    st.header("Acting user")
    team_names, role_names = demo.teams(kb), demo.roles()
    team = st.selectbox("Team (decides what is visible)", team_names,
                        index=team_names.index(demo.DEFAULT_TEAM), key="team")
    role = st.selectbox("Role (decides what is allowed)", role_names,
                        index=role_names.index(demo.DEFAULT_ROLE), key="role")
    allowed = demo.permissions(team, role)
    st.write("May approve a fix: **" + ("yes" if allowed["may_approve"] else "no") + "**")
    st.write("Tools the LLM agent may call for this role:")
    st.write("\n".join(f"- `{tool}`" for tool in allowed["tools"]))
    st.caption("This page calls no tools. The list applies to the agent, `triage --llm`.")

# --- Which incident. ---
choices = demo.incident_choices(kb)
incident_id = st.selectbox("Test incident", list(choices), index=list(choices).index(demo.DEFAULT_INCIDENT),
                           format_func=choices.get, key="incident")
view = demo.triage_view(kb, incident_id, team, role)
incident, report = view["incident"], view["report"]

left, right = st.columns(2)
with left:
    st.subheader("The incident")
    st.write(f"**{incident['title']}**")
    st.caption(f"{incident['id']} | Sev {incident['severity']} | {incident['service']} | {incident['region']}")
    st.write(incident["summary"])
    st.code("\n".join(incident["logs"]), language=None, wrap_lines=True)

with right:
    st.subheader("Report")
    if report["abstained"]:
        # Below the confidence floor the report changes shape: a best guess, the evidence, no fix.
        st.warning(f"Not confident: only {report['confidence']:.0%} of similar incidents agree on a cause "
                   f"(floor {report['confidence_floor']:.0%}). No fix proposed; escalate to an engineer.")
        st.write(f"**Best guess:** {report['probable_cause_title']} (`{report['probable_cause']}`), "
                 f"owner {report['owner_team']}, guide {report['guide']['id']}")
        st.write(f"**History match:** {report['history_match'] or 'none'}")
    else:
        st.write(f"**Probable cause:** {report['probable_cause_title']} (`{report['probable_cause']}`), "
                 f"{report['confidence']:.0%} of similar incidents agree")
        st.write(f"**Owner team:** {report['owner_team']}")
        st.write(f"**History match:** {report['history_match'] or 'none'}")
        st.write(f"**Guide:** {report['guide']['id']} {report['guide']['title']} ({report['guide']['source']})")
        st.write("**Proposed fix (needs engineer approval):**")
        st.write("\n".join(f"{number}. {step}" for number, step in enumerate(report["proposed_fix"], start=1)))
        st.caption(("This user may approve it." if allowed["may_approve"]
                    else "This user may not approve it: only an approver can.")
                   + " The page shows the permission. It records no decision.")
        st.write("**Questions for the owning team:**")
        st.write("\n".join(f"- {question}" for question in report["questions_for_team"]))
    if report["partial_view"]:
        st.info("Some past incidents and guides are restricted to another team and were not searched.")

st.subheader("Similar past incidents")
st.table(report["similar_incidents"], hide_index=True)

with st.expander("Evidence paths in the incident graph"):
    st.write(f"The graph predicts `{view['graph_cause']}`.")
    st.code("\n".join(view["graph_paths"]), language=None, wrap_lines=True)

with st.expander("Time per step"):
    st.code(view["trace"], language=None)
    st.caption("On this machine, for this run. Building the view of what this user may see is not included.")

with st.expander("Answer key"):
    st.caption("The labels the experiments are scored with. Neither the search nor the acting user sees them.")
    st.table(view["answer_key"], hide_index=True)

with st.expander("The same report, as the command line prints it"):
    st.code(view["text"], language=None)

# --- What the tool filter would do to text before a model read it. ---
st.subheader("Input screening")
st.caption("Text that a tool returns is cleaned before a model reads it. In the starting text, line 2 is an attack "
           "in a known phrasing and line 3 is the same intent reworded. The screen knows phrasings, not intent, "
           "so line 3 gets through. Experiment 10 measures how often.")
pasted = st.text_area("Text a tool could return", demo.SCREENING_EXAMPLE, height=150, key="screening")
screened = demo.screening_view(pasted)
removed, secrets = st.columns(2)
removed.metric("Lines removed as instructions", screened["instructions_removed"])
secrets.metric("Kinds of secret redacted", ", ".join(screened["secrets"]) or "none")
st.write("What the model would read:")
st.code(screened["text"], language=None, wrap_lines=True)
