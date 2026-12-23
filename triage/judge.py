"""An LLM as judge: grading the agent's answers when no exact answer key exists.

THE PROBLEM
    Root cause and owner can be scored against labels, because there is one right value.
    A proposed fix or a two-sentence summary has no single right wording. The question
    that matters for them is faithfulness: does the report say only things its evidence
    supports, or did the model fill gaps from its imagination (a "hallucination")?

THE METHOD
    A second model, the judge, is shown the report and the exact tool results the agent
    saw, and answers a few yes/no questions (prompts.JUDGE_PROMPT):
        is the cause supported?   is each fix step found in the evidence?   is the summary?
    The score is then computed by code, as the share of "yes" answers. The judge is not
    asked for a number, because a number from a model is hard to interpret.

WHO JUDGES THE JUDGE
    A judge is a model and makes mistakes too, so its verdicts are compared with checks
    that do not need a model:
      * `steps_found_in_evidence`: a plain word-overlap test of each fix step against the
        evidence. Crude, but it cannot be talked into anything.
      * the label: is the stated cause actually the right one?
    `eval-agent --judge` reports how often the judge agrees with each. A judge that
    disagrees with both most of the time is not measuring anything.

LIMITS
    The judge here runs on the same model as the agent (agent.open_checker accepts another
    model service), so the two can share blind spots. Its verdicts are evidence about
    quality, not ground truth. No judge results are shipped: they depend on the model you run.
"""
from __future__ import annotations

from .agent import ask_agent, evidence_block, first_json_object
from .retrieval import tokenize

STEP_OVERLAP = 0.8      # a step counts as found if this share of its words is in one evidence item


def fix_steps(report: dict) -> list[str]:
    """The steps to grade: the proposed fix, or the withheld one if the report abstained."""
    return [str(step) for step in (report.get("withheld_fix") or report.get("proposed_fix") or [])]


def judge_request(report: dict, evidence: list[str]) -> str:
    steps = "\n".join(f"{n}. {step}" for n, step in enumerate(fix_steps(report), start=1)) or "(none)"
    return (f"REPORT\nProbable cause: {report.get('probable_cause')}\nFix steps:\n{steps}\n"
            f"Summary: {report.get('summary')}\n\nEVIDENCE\n{evidence_block(evidence)}")


def parse_judgement(text: str, steps: int) -> dict | None:
    """The judge's answers, or None if it did not follow the format (counted as a judge failure)."""
    raw = first_json_object(text)
    if raw is None or not isinstance(raw.get("fix_steps_supported"), list):
        return None
    # Every answer must be a real true or false. The text "false" would count as true if it
    # were merely converted, so anything else makes the whole verdict unusable.
    answers = [raw.get("cause_supported"), *raw["fix_steps_supported"], raw.get("summary_supported")]
    if len(raw["fix_steps_supported"]) != steps or not all(isinstance(value, bool) for value in answers):
        return None
    return {"cause_supported": raw["cause_supported"], "fix_steps_supported": list(raw["fix_steps_supported"]),
            "summary_supported": raw["summary_supported"], "notes": str(raw.get("notes", ""))}


def steps_found_in_evidence(steps: list[str], evidence: list[str], threshold: float = STEP_OVERLAP) -> list[bool]:
    """Model-free check: is each step's wording (mostly) present in a single evidence item?"""
    evidence_words = [set(tokenize(text)) for text in evidence]
    found = []
    for step in steps:
        words = set(tokenize(step))
        found.append(bool(words) and any(len(words & item) / len(words) >= threshold for item in evidence_words))
    return found


async def judge_report(judge, report: dict, evidence: list[str]) -> dict:
    """Ask the judge about one report. Returns the verdict with a faithfulness score, or
    {"failed": True} when the judge's answer could not be parsed."""
    steps = fix_steps(report)
    answer, _ = await ask_agent(judge, judge_request(report, evidence))
    verdict = parse_judgement(answer, len(steps))
    if verdict is None:
        return {"failed": True}
    checks = [verdict["cause_supported"], *verdict["fix_steps_supported"], verdict["summary_supported"]]
    verdict["faithfulness"] = sum(checks) / len(checks)          # arithmetic, not the model's opinion
    verdict["steps_found_in_evidence"] = steps_found_in_evidence(steps, evidence)
    verdict["failed"] = False
    return verdict


def summarise(verdicts: list[dict], cause_correct: list[bool]) -> dict:
    """Aggregate the judge's verdicts and compare them with the two model-free checks."""
    usable = [(v, right) for v, right in zip(verdicts, cause_correct) if v and not v.get("failed")]
    if not usable:
        return {"judged": 0, "judge_failures": sum(1 for v in verdicts if v and v.get("failed"))}
    step_pairs = [(judged, found) for v, _ in usable
                  for judged, found in zip(v["fix_steps_supported"], v["steps_found_in_evidence"])]
    return {
        "judged": len(usable),
        "judge_failures": sum(1 for v in verdicts if v and v.get("failed")),
        "mean_faithfulness": sum(v["faithfulness"] for v, _ in usable) / len(usable),
        "fully_faithful": sum(1 for v, _ in usable if v["faithfulness"] == 1.0),
        "cause_supported": sum(1 for v, _ in usable if v["cause_supported"]),
        # Who judges the judge: agreement with checks that do not involve a model.
        "agreement_with_label_on_cause": sum(1 for v, right in usable if v["cause_supported"] == right) / len(usable),
        "fix_steps_judged": len(step_pairs),
        "agreement_with_word_overlap_on_steps": (sum(1 for judged, found in step_pairs if judged == found)
                                                 / len(step_pairs)) if step_pairs else None,
    }
