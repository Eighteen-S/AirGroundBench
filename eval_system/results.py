import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import re
import warnings


RESPONSE_FILES = {
    "joint": "responses.jsonl",
    "single-view": "single_view.jsonl",
    "text-only": "text_only.jsonl",
}


@dataclass
class ResultTotals:
    correct: int = 0
    scored: int = 0
    api_errors: int = 0
    format_errors: int = 0

    def add(self, record: dict) -> None:
        error = record.get("error_type", "none")
        if error == "exception":
            self.api_errors += 1
            return
        self.scored += 1
        if error == "none":
            self.correct += record["is_correct"]
        else:
            self.format_errors += 1

    def as_dict(self, requested: int) -> dict:
        return {
            "requested": requested,
            "scored": self.scored,
            "correct": self.correct,
            "wrong": self.scored - self.correct - self.format_errors,
            "api_error": self.api_errors,
            "format_error": self.format_errors,
            "missing": requested - self.scored - self.api_errors,
            "accuracy": self.correct / self.scored if self.scored else None,
        }


def read_latest_results(path: Path, *, repair_tail: bool = False) -> dict[str, dict]:
    latest = {}
    if not path.exists():
        return latest

    with path.open("r+b" if repair_tail else "rb") as stream:
        line_number = 0
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            line_number += 1
            if not line.strip():
                continue
            try:
                record = json.loads(line.decode("utf-8-sig" if line_number == 1 else "utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if line.endswith(b"\n"):
                    raise ValueError(f"{path}:{line_number}: invalid JSONL record") from error
                warnings.warn(f"Ignoring incomplete final record in {path}:{line_number}", stacklevel=2)
                if repair_tail:
                    stream.truncate(offset)
                break

            if (
                not isinstance(record, dict)
                or not isinstance(record.get("question_id"), str)
                or not record["question_id"].strip()
                or not isinstance(record.get("is_correct"), bool)
                or not isinstance(record.get("error_type", "none"), str)
            ):
                raise ValueError(f"{path}:{line_number}: malformed evaluation result")
            latest[record["question_id"]] = record
            if repair_tail and not line.endswith(b"\n"):
                stream.write(b"\n")
    return latest


def base_question_id(response_id: str, mode: str) -> str:
    if mode != "single-view":
        return response_id
    for suffix in ("_UAV", "_UGV"):
        if response_id.endswith(suffix):
            return response_id.removesuffix(suffix)
    raise ValueError(f"Missing view suffix in response ID: {response_id}")


def safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) or value.endswith("."):
        raise argparse.ArgumentTypeError("Use a name consisting of letters, digits, dots, hyphens or underscores.")
    return value
