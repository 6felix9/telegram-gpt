"""Pick a fixed, type-proportional sample: 100 test questions and 20 dev ones.

The ids are committed so every run uses the same questions. Dev questions are
for trial runs and debugging only and never overlap the test set."""
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data" / "longmemeval_s_cleaned.json"


def kind(item):
    return "abstention" if item["question_id"].endswith("_abs") else item["question_type"]


def allocate(sizes, total):
    """Largest-remainder proportional allocation."""
    n = sum(sizes.values())
    exact = {k: total * v / n for k, v in sizes.items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - out[k], reverse=True)[: total - sum(out.values())]:
        out[k] += 1
    return out


def main():
    groups = defaultdict(list)
    for item in json.loads(DATA.read_text()):
        groups[kind(item)].append(item["question_id"])
    rng = random.Random(20261226)
    for ids in groups.values():
        ids.sort()
        rng.shuffle(ids)
    sizes = {k: len(v) for k, v in groups.items()}
    test_n, dev_n = allocate(sizes, 100), allocate(sizes, 20)
    test = {k: groups[k][: test_n[k]] for k in sorted(groups)}
    dev = {k: groups[k][test_n[k]: test_n[k] + dev_n[k]] for k in sorted(groups)}
    # Trial: one dev question from each of five types.
    trial = [dev[k][0] for k in ("single-session-user", "single-session-assistant",
                                 "multi-session", "temporal-reasoning", "knowledge-update")]
    (HERE / "questions.json").write_text(json.dumps(
        {"test": test, "dev": dev, "trial": trial}, indent=1) + "\n")
    print("test", test_n, "dev", dev_n)


if __name__ == "__main__":
    main()
