"""Blind grading and reporting.

    python score.py export --name trial    # shuffled prompts, no model or setup
    (a judge writes judge/grades_*.json: {"<id>": "yes" | "no", ...})
    python score.py report --name trial
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from prepare import DATA, kind

HERE = Path(__file__).resolve().parent
BATCH = 40

# Grading prompts copied from LongMemEval's src/evaluation/evaluate_qa.py
# (MIT licence, https://github.com/xiaowu0162/LongMemEval).
_HEAD = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
         "response contains the correct answer. Otherwise, answer no. ")
_EQUIV = ("If the response is equivalent to the correct answer or contains all the intermediate steps to get the "
          "correct answer, you should also answer yes. If the response only contains a subset of the information "
          "required by the answer, answer no. ")
_TAIL = "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
DEFAULT_PROMPT = _HEAD + _EQUIV + _TAIL
PROMPTS = {
    "temporal-reasoning": _HEAD + _EQUIV + (
        "In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number "
        "of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer "
        "is 18), the model's response is still correct. ") + _TAIL,
    "knowledge-update": _HEAD + (
        "If the response contains some previous information along with an updated answer, the response should be "
        "considered as correct as long as the updated answer is the required answer.") + _TAIL,
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a response from a model. Please "
        "answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to "
        "reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's "
        "personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response "
        "correct? Answer yes or no only."),
    "abstention": (
        "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if "
        "the model correctly identifies the question as unanswerable. The model could say that the information is "
        "incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\n"
        "Explanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? "
        "Answer yes or no only."),
}


def load(name):
    out = HERE / "results" / name
    rows = [json.loads(x) for x in (out / "answers.jsonl").read_text().splitlines()]
    items = {i["question_id"]: i for i in json.loads(DATA.read_text())}
    return out, rows, items


def item_id(row):
    return hashlib.sha256(f"{row['model']}|{row['setup']}|{row['question_id']}".encode()).hexdigest()[:12]


def export(name):
    out, rows, items = load(name)
    judge = out / "judge"
    judge.mkdir(exist_ok=True)
    tasks = []
    for row in rows:
        item = items[row["question_id"]]
        prompt = PROMPTS.get(kind(item), DEFAULT_PROMPT)
        tasks.append({"id": item_id(row), "prompt": prompt.format(item["question"], item["answer"], row["hypothesis"])})
    random.Random(7).shuffle(tasks)
    for n in range(0, len(tasks), BATCH):
        (judge / f"tasks_{n // BATCH:02d}.json").write_text(
            json.dumps(tasks[n:n + BATCH], indent=1, ensure_ascii=False))
    print(f"{len(tasks)} answers to grade in {judge}")


def report(name):
    out, rows, items = load(name)
    grades = {}
    for path in sorted((out / "judge").glob("grades_*.json")):
        grades.update(json.loads(path.read_text()))
    missing = [r for r in rows if grades.get(item_id(r)) not in ("yes", "no")]
    if missing:
        raise SystemExit(f"{len(missing)} answers have no valid grade")
    graded = [{**r, "type": kind(items[r["question_id"]]), "correct": grades[item_id(r)] == "yes"} for r in rows]
    (out / "graded.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in graded))

    groups = defaultdict(list)
    for r in graded:
        groups[r["model"], r["setup"]].append(r)
    mean = lambda rs, f: sum(f(r) for r in rs) / len(rs)  # noqa: E731

    def seconds(rs):
        known = [r["seconds"] for r in rs if r["seconds"] is not None]
        return f"{sum(known) / len(known):.1f}" if known else "n/a"

    lines = ["| Model | Setup | Correct | Input tokens per answer | Calls | Seconds | Summary tokens per history |",
             "|---|---|---|---|---|---|---|"]
    for (model, setup), rs in groups.items():
        summary = mean(rs, lambda r: r.get("summary_usage", {}).get("input", 0))
        lines.append(
            f"| {model} | {setup} | {sum(r['correct'] for r in rs)}/{len(rs)} "
            f"({mean(rs, lambda r: r['correct']):.0%}) | {mean(rs, lambda r: r['input_tokens']):,.0f} | "
            f"{mean(rs, lambda r: r['calls']):.1f} | {seconds(rs)} | {summary:,.0f} |")
    types = sorted({r["type"] for r in graded})
    lines += ["", "| Model | Setup | " + " | ".join(types) + " |", "|---|---|" + "---|" * len(types)]
    for (model, setup), rs in groups.items():
        cells = []
        for t in types:
            of_type = [r for r in rs if r["type"] == t]
            cells.append(f"{sum(r['correct'] for r in of_type)}/{len(of_type)}")
        lines.append(f"| {model} | {setup} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("export", "report"))
    p.add_argument("--name", required=True)
    a = p.parse_args()
    {"export": export, "report": report}[a.command](a.name)
