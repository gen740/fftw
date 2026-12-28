"""Summarize matched FFTW executions without dropping unselected plans."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(directory):
    plans = {}
    with (directory / "plans.csv").open() as f:
        for r in csv.DictReader(f):
            p = (r["seed"], int(r["n"]), int(r["sign"]), r["mode"], int(r["patched"]))
            assert p not in plans
            plans[p] = (float(r["planning_ms"]), "dft-reflect-neon-" in r["plan"])
    cases = defaultdict(lambda: defaultdict(list))
    with (directory / "rows.csv").open() as f:
        for r in csv.DictReader(f):
            key = int(r["n"]), int(r["sign"]), r["mode"]
            seed = r["seed"]
            trial = cases[key][seed]
            assert int(r["round"]) == len(trial)
            assert int(r["reflect"]) == plans[seed, *key, 1][1]
            assert not plans[seed, *key, 0][1]
            assert 0 <= float(r["relative_l2"]) < 1e-12
            a, b = float(r["before_ns"]), float(r["after_ns"])
            trial.append((a, b, a / b, float(r["relative_l2"])))
    assert len(plans) == 2 * sum(map(len, cases.values()))
    with (directory / "summary.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "n",
                "sign",
                "mode",
                "processes",
                "reflect_plans",
                "process_wins",
                "pairs",
                "wins",
                "before_ns",
                "after_ns",
                "paired_speedup",
                "min_process_speedup",
                "max_process_speedup",
                "before_plan_ms",
                "after_plan_ms",
                "max_relative_l2",
            ]
        )
        for key, runs in sorted(cases.items()):
            assert all(len(v) == 20 for v in runs.values())
            a, b, ratios, errors = zip(*(row for v in runs.values() for row in v))
            by_run = [median(row[2] for row in v) for v in runs.values()]
            chosen = sum(plans[seed, *key, 1][1] for seed in runs)
            costs = [median(plans[seed, *key, i][0] for seed in runs) for i in [0, 1]]
            out.writerow(
                [
                    *key,
                    len(runs),
                    chosen,
                    sum(x > 1 for x in by_run),
                    len(a),
                    sum(x > 1 for x in ratios),
                    round(median(a), 2),
                    round(median(b), 2),
                    round(median(ratios), 5),
                    round(min(by_run), 5),
                    round(max(by_run), 5),
                    *costs,
                    max(errors),
                ]
            )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
