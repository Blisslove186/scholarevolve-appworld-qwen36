"""Validate a traced ScholarEvolve development run without starting a model."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scholarevolve.envs.appworld.host import append_observation, messages_from_transcript


MODEL = "Qwen/Qwen3.6-27B"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: cannot read complete JSON") from error


def _index_rows(rows: Any, expected_ids: set[str], label: str) -> dict[str, dict[str, Any]]:
    _require(isinstance(rows, list) and all(
        isinstance(row, dict) and isinstance(row.get("task_id"), str) for row in rows
    ),
             f"{label}: expected a list of records")
    indexed = {row.get("task_id"): row for row in rows}
    _require(set(indexed) == expected_ids and len(rows) == len(indexed),
             f"{label}: expected one record per selected task")
    return indexed


def _request_pairs(path: Path, task_id: str, attempt_id: str) -> tuple[
    dict[int, list[tuple[dict[str, Any], dict[str, Any]]]], dict[str, Any], int
]:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: cannot read complete JSONL") from error

    attempts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        _require(isinstance(row, dict) and row.get("task_id") == task_id
                 and isinstance(row.get("attempt_id"), str), f"{path}: invalid task/attempt")
        attempts[row["attempt_id"]].append(row)
    _require(bool(attempts) and list(attempts)[-1] == attempt_id,
             f"{path}: no trace for final task attempt")

    final_pairs: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    total_attempts = 0
    for name, events in attempts.items():
        first, last = events[0], events[-1]
        _require(first.get("event") == "task_start" and first.get("sequence") == 0
                 and first.get("step") == 0 and last.get("event") == "task_end",
                 f"{path}: attempt {name} has incomplete task boundaries")
        http_events = events[1:-1]
        _require(len(http_events) % 2 == 0 and last.get("sequence") == len(http_events) // 2,
                 f"{path}: attempt {name} has unmatched HTTP requests")
        previous_step = 0
        for sequence, (request, response) in enumerate(
            zip(http_events[::2], http_events[1::2]), start=1
        ):
            step = request.get("step")
            _require(request.get("event") == "request" and request.get("sequence") == sequence
                     and response.get("event") in {"response", "transport_error"}
                     and response.get("sequence") == sequence and response.get("step") == step
                     and type(step) is int and 1 <= step and step >= previous_step
                     and isinstance(request.get("request"), dict),
                     f"{path}: invalid or unmatched HTTP request {sequence}")
            if response["event"] == "response":
                _require(type(response.get("http_status")) is int
                         and (response["http_status"] >= 400
                              or isinstance(response.get("response"), dict)),
                         f"{path}: HTTP request {sequence} lacks its response")
            total_attempts += 1
            if name == attempt_id:
                final_pairs[step].append((request["request"], response))
            previous_step = step
    return dict(final_pairs), attempts[attempt_id][-1], total_attempts


def _check_history(
    pairs: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]],
    config: dict[str, Any],
    status: dict[str, Any],
    template_text: str,
) -> tuple[int, int]:
    task_id = status["task_id"]
    steps = status.get("steps")
    _require(type(steps) is int and steps > 0 and set(pairs) == set(range(1, steps + 1)),
             f"{task_id}: recorded step(s) missing an actual request")
    trajectory = status.get("trajectory")
    _require(isinstance(trajectory, list)
             and all(isinstance(row, dict) for row in trajectory)
             and [row.get("step") for row in trajectory] == list(range(1, len(trajectory) + 1))
             and len(trajectory) in {steps, steps - 1},
             f"{task_id}: malformed or incomplete executed trajectory")
    if len(trajectory) < steps:
        _require(bool(status.get("error")), f"{task_id}: terminal decision has no execution/error")

    instruction = status.get("instruction")
    _require(isinstance(instruction, str) and bool(instruction), f"{task_id}: missing instruction")
    messages = pairs[1][0][0].get("messages")
    _require(isinstance(messages, list) and all(isinstance(message, dict) for message in messages),
             f"{task_id}: invalid first request messages")
    policy_shape = messages_from_transcript(template_text, {"instruction": instruction})
    last_content = messages[-1].get("content") if messages else None
    _require([message.get("role") for message in messages]
             == [message["role"] for message in policy_shape]
             and isinstance(last_content, str)
             and last_content.endswith(f"Task: {instruction}\n"),
             f"{task_id}: first request does not match task prompt shape")
    model_args = config["model_args"]
    wanted_template_kwargs = model_args.get("extra_body", {}).get("chat_template_kwargs", {})
    visible_history = list(messages)
    model_steps = 0
    synthetic_stops = 0
    for step, attempts in pairs.items():
        for request, _ in attempts:
            _require(request.get("model") == MODEL and request.get("messages") == visible_history
                     and request.get("store") is False
                     and request.get("temperature") == model_args.get("temperature")
                     and request.get("max_completion_tokens") == model_args.get(
                         "max_completion_tokens"
                     )
                     and request.get("chat_template_kwargs", {}) == wanted_template_kwargs,
                     f"{task_id} step {step}: request settings or full history differ")
        if step > len(trajectory):
            continue
        entry = trajectory[step - 1]
        code, output, raw_text = (entry.get(field) for field in ("code", "output", "raw_text"))
        _require(all(isinstance(value, str) for value in (code, output, raw_text))
                 and bool(code.strip()), f"{task_id} step {step}: missing executed code/output")
        metadata = entry.get("metadata")
        _require(isinstance(metadata, dict), f"{task_id} step {step}: missing metadata")
        if metadata.get("context_exhausted"):
            _require(step == steps and raw_text == "[context exhausted]"
                     and attempts[-1][1].get("http_status") == 400,
                     f"{task_id} step {step}: synthetic overflow stop lacks a matching rejection")
            synthetic_stops += 1
            continue
        response_event = attempts[-1][1]
        response = response_event.get("response")
        choices = response.get("choices") if isinstance(response, dict) else None
        _require(response_event.get("http_status") == 200 and isinstance(choices, list)
                 and len(choices) == 1 and isinstance(choices[0], dict)
                 and isinstance(choices[0].get("message"), dict)
                 and choices[0]["message"].get("content") == raw_text
                 and isinstance(choices[0].get("finish_reason"), str),
                 f"{task_id} step {step}: executed step lacks its model reply")
        usage = response.get("usage")
        recorded_usage = entry.get("usage")
        _require(isinstance(usage, dict) and isinstance(recorded_usage, dict)
                 and all(type(usage.get(field)) is int and usage[field] >= 0
                         and recorded_usage.get(field) == usage[field]
                         for field in ("prompt_tokens", "completion_tokens", "total_tokens")),
                 f"{task_id} step {step}: missing or inconsistent token usage")
        append_observation(visible_history, raw_text=raw_text, output=output)
        model_steps += 1
    return model_steps, synthetic_stops


def check_dev(run_dir: Path, expected_ids: list[str], smoke: bool) -> dict[str, Any]:
    """Check 2 smoke tasks or 12 development tasks. Raise ValueError on missing evidence."""
    expected = set(expected_ids)
    target = 2 if smoke else 12
    dataset = "dev_se_qwen36_smoke" if smoke else "dev_se_qwen36_12"
    _require(len(expected_ids) == len(expected) == target, f"expected {target} unique task IDs")
    trial_dir = Path(run_dir) / "trial1"
    config = _read_json(trial_dir / "runner_config.json")
    _require(isinstance(config, dict) and config.get("dataset") == dataset
             and config.get("task_ids") == expected_ids and config.get("model") == MODEL
             and config.get("max_steps") == 100
             and isinstance(config.get("model_args"), dict),
             f"{trial_dir}: wrong model, split or task list")
    args = config["model_args"]
    body = args.get("extra_body")
    _require(args.get("temperature") == 0.0 and args.get("max_completion_tokens") == 65536
             and isinstance(body, dict)
             and body.get("chat_template_kwargs") == {
                 "enable_thinking": True, "preserve_thinking": False
             },
             f"{trial_dir}: wrong Qwen generation settings")
    try:
        template_text = Path(config["prompt_template"]).read_text(encoding="utf-8")
    except (KeyError, OSError, ValueError) as error:
        raise ValueError(f"{trial_dir}: missing prompt template") from error
    result = _read_json(trial_dir / "runner_output.json")
    _require(isinstance(result, dict), f"{trial_dir}: expected a runner result object")
    cells = _index_rows(result.get("cells"), expected, f"{trial_dir}/cells")
    statuses = _index_rows(result.get("statuses"), expected, f"{trial_dir}/statuses")

    model_steps = context_stops = http_attempts = history_checks = 0
    for task_id in expected_ids:
        cell, status = cells[task_id], statuses[task_id]
        _require(cell.get("scored") is True and cell.get("infra_error") is False
                 and cell.get("reward") in (0, 1) and status.get("infra_error") is False
                 and isinstance(status.get("finished_at"), str),
                 f"{task_id}: missing final scored outcome")
        pairs, final, attempts = _request_pairs(
            Path(run_dir) / "request_traces" / f"{task_id}.jsonl",
            task_id, status.get("dev_trace_attempt_id", ""),
        )
        _require(all(final.get(key) == status.get(key) for key in
                     ("completed", "error_stage", "infra_error", "stopped_reason")),
                 f"{task_id}: recorded terminal trace differs from runner status")
        executed, overflows = _check_history(pairs, config, status, template_text)
        if smoke:
            _require(executed > 0, f"{task_id}: smoke test did not execute a real model step")
        model_steps += executed
        context_stops += overflows
        http_attempts += attempts
        history_checks += len(pairs) - 1
    if smoke:
        _require(history_checks > 0, "smoke test did not send a follow-up with history")
    return {"dataset": dataset, "scored_tasks": target, "executed_model_steps": model_steps,
            "context_stops": context_stops, "http_attempts": http_attempts,
            "history_followups": history_checks}
