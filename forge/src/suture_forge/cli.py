"""CLI: pilot, split, leakprobe, benchmark (same contract as sibling forge repos)."""

from __future__ import annotations

import json
import os
import random

import click

from . import contamination
from .generate import task
from .schema import Task


def _dump(tasks: list[Task], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")


def _load(path: str) -> list[Task]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(Task.model_validate_json(line))
    return out


def _bin_key(t: Task) -> tuple:
    """CONTRACTS §4: stratify on (difficulty decile, discrepancy class)."""
    decile = min(9, int(t.difficulty * 10))
    cls = "PASS" if t.expected.verdict == "PASS" else \
        ",".join(sorted({d.type.value for d in t.expected.discrepancies}))
    return (decile, cls)


@click.group()
def cli():
    pass


def _parse_types(raw: str):
    from .schema import DiscrepancyType
    return tuple(DiscrepancyType(x.strip()) for x in raw.split(",") if x.strip())


@cli.command()
@click.option("--seed", default=7)
@click.option("--n", default=400)
@click.option("--out", default="data/pilot.jsonl")
@click.option("--boost-types", default="",
              help="Comma DiscrepancyType ids to oversample on FLAG tasks")
@click.option("--boost-frac", default=0.0, type=float,
              help="P(force one boosted type) when n_discrepancies>0")
def pilot(seed: int, n: int, out: str, boost_types: str, boost_frac: float) -> None:
    rng = random.Random(seed)
    boosted = _parse_types(boost_types)
    tasks = [task(rng, seed, n_discrepancies=rng.choice([0, 1, 1, 2]),
                  difficulty=round(rng.random(), 2),
                  boost_types=boosted, boost_frac=boost_frac) for _ in range(n)]
    _dump(tasks, out)
    n_flag = sum(1 for t in tasks if t.expected.verdict == "FLAG")
    click.echo(f"wrote {n} tasks to {out} ({n_flag} FLAG)")


@cli.command()
@click.option("--seed", default=777)
@click.option("--n", default=1000)
@click.option("--out", default="data/benchmark.jsonl")
@click.option("--train", default="data/train.jsonl")
def benchmark(seed: int, n: int, out: str, train: str) -> None:
    """Held-out golden benchmark (seed 777), signature-disjoint from train."""
    rng = random.Random(seed)
    tasks = [task(rng, seed, n_discrepancies=rng.choice([0, 1, 1, 2]),
                  difficulty=round(rng.random(), 2)) for _ in range(n)]
    _dump(tasks, out)
    n_flag = sum(1 for t in tasks if t.expected.verdict == "FLAG")
    overlap = 0
    if os.path.exists(train):
        overlap = contamination.split_overlap(_load(train), tasks)
    click.echo(f"wrote {n} benchmark tasks to {out} ({n_flag} FLAG) "
               f"train_overlap={overlap}")
    if overlap > 0:
        raise SystemExit("benchmark overlaps train > 0")


@cli.command()
@click.option("--pilot", default="data/pilot.jsonl")
@click.option("--out-train", default="data/train.jsonl")
@click.option("--out-val", default="data/val.jsonl")
def split(pilot: str, out_train: str, out_val: str) -> None:
    tasks = _load(pilot)
    bins: dict[tuple, list[Task]] = {}
    for t in tasks:
        bins.setdefault(_bin_key(t), []).append(t)
    train, val = [], []
    rng = random.Random(7)
    for group in bins.values():
        group = sorted(group, key=lambda t: t.task_id)
        rng.shuffle(group)
        # Singleton (decile, class) bins would all land in val if n_val=max(1, 20%).
        if len(group) == 1:
            train.extend(group)
            continue
        n_val = max(1, min(len(group) - 1, round(len(group) * 0.2)))
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    _dump(sorted(train, key=lambda t: t.task_id), out_train)
    _dump(sorted(val, key=lambda t: t.task_id), out_val)
    overlap = contamination.split_overlap(train, val)
    click.echo(f"train={len(train)} val={len(val)} overlap={overlap}")
    if overlap > 0:
        raise SystemExit("split overlap > 0")


@cli.command()
@click.option("--train", default="data/train.jsonl")
@click.option("--eval-file", default="data/val.jsonl")
def leakprobe(train: str, eval_file: str) -> None:
    train_tasks = _load(train)
    eval_tasks = _load(eval_file)
    index = contamination.build_train_index(train_tasks)
    clean = contamination.probe(index, eval_tasks)
    leaked_index = dict(index)
    for i in range(min(10, len(eval_tasks))):
        leaked_index[eval_tasks[i].signature] = "LEAK"
    leaked = contamination.probe(leaked_index, eval_tasks)
    click.echo(f"clean: {clean['n_leaked']}/{clean['n_eval']}  leaked: {leaked['n_leaked']}/{leaked['n_eval']}")
    if clean["n_leaked"] != 0 or leaked["n_leaked"] < 10:
        raise SystemExit("contamination monitor failed the ROC check")


@cli.command("class-report")
@click.option("--gold", required=True, help="Forge Task JSONL")
@click.option("--pred", required=True, help="Eval JSONL with task_id + predicted")
def class_report(gold: str, pred: str) -> None:
    """Per-class recall/precision vs gold. Never trains; diagnosis only."""
    from .score import per_class_report, predicted_from_eval_row

    gold_tasks = _load(gold)
    by_id = {}
    with open(pred) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                by_id[row["task_id"]] = predicted_from_eval_row(row)
    expected = [t.expected for t in gold_tasks if t.task_id in by_id]
    predicted = [by_id[t.task_id] for t in gold_tasks if t.task_id in by_id]
    table = per_class_report(expected, predicted)
    click.echo(f"{'type':22} {'gold':>5} {'pred':>5} {'fp':>5} {'rec':>6} {'prec':>6}")
    for name, row in table.items():
        click.echo(f"{name:22} {row['gold_n']:5d} {row['pred_n']:5d} "
                   f"{row['fp']:5d} {row['recall']:6.3f} {row['precision']:6.3f}")


@cli.command("numeric-slice")
@click.option("--gold", required=True, help="Forge Task JSONL")
@click.option("--pred", required=True, help="Eval JSONL with task_id + predicted")
def numeric_slice_cmd(gold: str, pred: str) -> None:
    """LIMIT_*/DEDUCTIBLE_* FN/FP by difficulty and FP gold label. Never trains."""
    from .score import numeric_error_slice, predicted_from_eval_row

    gold_tasks = _load(gold)
    by_id = {}
    with open(pred) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                by_id[row["task_id"]] = predicted_from_eval_row(row)
    table = numeric_error_slice(gold_tasks, by_id)
    click.echo(f"{'type':22} {'tp':>5} {'fn':>5} {'fp':>5}  fn_decile  fp_gold")
    for name, row in table.items():
        dec = ",".join(f"{k}:{v}" for k, v in sorted(row["fn_decile"].items()))
        gold_fp = ",".join(f"{k}:{v}" for k, v in sorted(row["fp_gold"].items()))
        click.echo(
            f"{name:22} {row['tp']:5d} {row['fn']:5d} {row['fp']:5d}  {dec}  {gold_fp}")


if __name__ == "__main__":
    cli()
