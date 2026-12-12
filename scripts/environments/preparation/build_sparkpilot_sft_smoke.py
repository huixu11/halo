"""Generate deterministic SparkPilot SFT smoke data from recorded train scenarios.

Run from the repository root. The rule demos are for smoke tests, not evaluation. A row carries its bare record id,
so no memory budget limits its repair.
"""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from halo.environments.tasks.sparkpilot_service.client import parse_job_id

# The Spark service package's data folder, by its path from the repository root.
DATA = Path(*"halo.environments.tasks.sparkpilot_service".split("."), "data")
OUT = Path("examples/sft/nemotron_h/sparkpilot-smoke.jsonl")
REFERENCE = {"agg_skew": "702475215", "broadcast_join": "384364310", "collect_big": "986906072"}
MEMORY = "spark.executor.memory"
BROADCAST = "spark.sql.autoBroadcastJoinThreshold"
MAX_RESULT = "spark.driver.maxResultSize"
REPAIRS = {
    ("agg_skew", "executor_oom"): (MEMORY, "2g", "An executor ran out of heap during aggregation."),
    ("collect_big", "driver_max_result_size"): (
        MAX_RESULT,
        "1g",
        "The collected output exceeded the driver result cap.",
    ),
    ("broadcast_join", "broadcast_oom_driver"): (BROADCAST, "-1", "The driver could not materialize the broadcast."),
}
TRANSIENT = {
    "executor_lost": "The task lost an executor. Retry once before changing the configuration.",
    "fetch_failed": "A shuffle fetch failed. Retry once to regenerate the missing shuffle output.",
}


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def tool(name, description, properties=None):
    properties = properties or {}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


def append_call(messages, name, result, arguments=None):
    call_id = f"call_{len(messages)}"
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments or {}},
                }
            ],
        }
    )
    messages.append({"role": "tool", "name": name, "tool_call_id": call_id, "content": result})


def main():
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    train = read_rows(DATA / "sparkpilot_train.jsonl")
    held = read_rows(DATA / "sparkpilot_train.eval.jsonl")
    # The split holds out each task's start cells on their own, so one cell may start a failure in one split and a
    # slow start in the other; a demo still never reruns onto any eval start cell.
    held_starts = {(row["task"], row["job"], row["start_cell_id"]) for row in held}
    if held_starts.intersection((row["task"], row["job"], row["start_cell_id"]) for row in train):
        raise ValueError("SparkPilot train and evaluation start cells of one task overlap")
    held_cells = {(row["job"], row["start_cell_id"]) for row in held}
    clean = defaultdict(list)
    records = {}
    for name in ("replay.jsonl.gz", "replay_faults.jsonl.gz"):
        for record in read_rows(DATA / name):
            if record["status"] != "infra_error":
                records[record["record_id"]] = record
                if (record.get("fault") or "none") == "none":
                    clean[record["job"], tuple(sorted(record["config"].items()))].append(record)
    for group in clean.values():
        group.sort(key=lambda record: record["run_idx"])
    tools = [
        tool("get_summary", "Get the job configuration and the last execution result."),
        tool(
            "set_config",
            "Change one allowlisted Spark setting.",
            {
                "key": {"type": "string", "enum": [MEMORY, BROADCAST, MAX_RESULT]},
                "value": {"type": "string"},
            },
        ),
        tool("rerun", "Rerun the job with the current configuration."),
    ]
    random.Random(23).shuffle(train)
    counts, kinds, used, seen, output = Counter(), Counter(), set(), set(), []
    for scenario in train:
        if scenario["task"] != "failure":
            continue
        job, start_cell = scenario["job"], scenario["start_cell_id"]
        start = records[parse_job_id(scenario["spark_job_id"])[0]]
        failure = start["failure_type"]
        if counts[job] >= 85 or (job, start_cell) in used:
            continue
        config = start["config"].copy()
        key = None
        if scenario["fault"] != "none" and failure in TRANSIENT:
            diagnosis = TRANSIENT[failure]
        elif scenario["fault"] == "none" and (job, failure) in REPAIRS:
            key, value, diagnosis = REPAIRS[job, failure]
            if config[key] == value:
                continue
            config[key] = value
        else:
            continue
        candidates = clean.get((job, tuple(sorted(config.items()))), [])
        if not candidates or (job, candidates[0]["cell_id"]) in held_cells:
            continue
        cell = candidates[0]["cell_id"]
        digest = hashlib.sha256(f"0|{start['record_id']}|1|{cell}".encode()).hexdigest()
        result = candidates[int(digest, 16) % len(candidates)]
        if result["status"] != "success" or result["output_checksum"] != REFERENCE[job]:
            continue
        # Keep the observation concise and omit network addresses and raw JVM logs.
        evidence = diagnosis.split(". ", 1)[0].rstrip(".") + "."
        messages = [
            {
                "role": "user",
                "content": f"Diagnose the failed Spark job `{job}` and recover it without changing its output. Verify the result before reporting success.",
            }
        ]
        append_call(
            messages,
            "get_summary",
            f"Job: {job}\nCurrent config: {json.dumps(start['config'], sort_keys=True)}\nLast run: {start['status']}. {evidence}",
        )
        if key:
            append_call(
                messages,
                "set_config",
                f"Set {key} = {value} (was {start['config'][key]}). It takes effect on the next rerun.",
                {"key": key, "value": value},
            )
        append_call(
            messages,
            "rerun",
            f"Rerun #1 succeeded. Rows: {result['output_rows']}; output checksum: {result['output_checksum']}; reference checksum: {REFERENCE[job]}.",
        )
        action = (
            f"Set `{key}` to `{value}` and reran the same job."
            if key
            else "Reran the same job without a config change."
        )
        messages.append(
            {
                "role": "assistant",
                "content": f"{evidence} {action} The recorded rerun succeeded and its output checksum matched the reference.",
            }
        )
        for index, message in enumerate(messages):
            if message["role"] == "assistant":
                prefix = messages[: index + 1]
                encoded = json.dumps(prefix, sort_keys=True)
                if encoded not in seen:
                    seen.add(encoded)
                    output.append(
                        {
                            "messages": prefix,
                            "tools": tools,
                            "source": "recorded_replay_rule_demo",
                            "spark_job_id": start["record_id"],
                            "rerun_record_id": result["record_id"],
                        }
                    )
        counts[job] += 1
        kinds[failure] += 1
        used.add((job, start_cell))
    if set(counts) != set(REFERENCE) or len(output) < 400:
        raise ValueError(f"Not enough replay-backed examples: {len(output)} rows from {dict(counts)}")
    OUT.write_text("".join(json.dumps(row) + "\n" for row in output))
    print(f"{len(output)} rows, {sum(counts.values())} scenarios: {dict(counts)}; diagnoses: {dict(kinds)}")


if __name__ == "__main__":
    main()
