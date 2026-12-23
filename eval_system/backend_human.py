from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .dataset import QuestionItem
from .results import read_latest_results
from .utils import file_to_data_url, render_marks_and_to_data_url, resolve_image_path


class EvalState:
    def __init__(self, items: list[QuestionItem], path: Path, *, resume: bool, data_root: Path, profile: str, fingerprints: dict[str, str]):
        self.items = items
        self.path = path
        self.data_root = data_root
        self.profile = profile
        self.fingerprints = fingerprints
        self.index = 0
        self.by_id = {item.question_id: item for item in items}
        records = read_latest_results(path, repair_tail=True) if resume else {}
        self.answers = {
            key: record["parsed_answer"] for key, record in records.items()
            if key in self.by_id and record.get("evaluation_profile") == profile
            and record.get("parsed_answer") in ("A", "B", "C", "D")
        }

    def set_answer(self, question_id: str, answer: str) -> None:
        item = self.by_id[question_id]
        record = {
            "question_id": question_id,
            "parsed_answer": answer,
            "is_correct": answer == item.correct_answer,
            "raw_response_text": answer,
            "parse_method": "human_input",
            "error_type": "none",
            "error_message": "",
            "extra": {"human_eval": True},
            "evaluation_profile": self.profile,
            "image_fingerprint": self.fingerprints[question_id],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.answers[question_id] = answer

    def current_payload(self, direction: str | None) -> dict:
        total = len(self.items)
        if direction == "prev":
            self.index = max(0, self.index - 1)
        elif direction == "next":
            self.index = min(total, self.index + 1)
            if self.index == total and len(self.answers) < total:
                self.index = next(i for i, item in enumerate(self.items) if item.question_id not in self.answers)
        progress = {"current": self.index + 1, "total": total, "answered": len(self.answers)}
        if self.index >= total:
            return {"status": "completed", "progress": progress}

        item = self.items[self.index]
        images = {}
        for view, relative in zip(("uav", "ugv"), item.images):
            image = resolve_image_path(image_rel=relative, data_root=self.data_root)
            boxes = item.marks.get(view)
            encoded = render_marks_and_to_data_url(image_path=image, marks=boxes) if boxes else file_to_data_url(image)
            images[f"{view}_image"] = encoded
        return {
            "status": "active",
            "progress": progress,
            "item": {
                "question_id": item.question_id,
                "question": item.question,
                "options": dict(zip("ABCD", item.options)),
                "selected_answer": self.answers.get(item.question_id),
                **images,
            },
        }


class HumanEvalHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, state: EvalState, **kwargs):
        self.state = state
        super().__init__(*args, directory=str(Path(__file__).parent / "templates"), **kwargs)

    def send_json(self, payload: dict) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        target = urlparse(self.path)
        if target.path != "/api/state":
            super().do_GET()
            return
        direction = parse_qs(target.query).get("nav", [None])[0]
        try:
            payload = self.state.current_payload(direction)
        except (OSError, ValueError):
            self.send_error(500, "Could not load the question images")
            return
        self.send_json(payload)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/submit":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 16384:
                raise ValueError
            item = json.loads(self.rfile.read(length))
            if not isinstance(item, dict):
                raise ValueError
            question_id = item.get("question_id")
            answer = item.get("answer")
            if not isinstance(question_id, str) or question_id not in self.state.by_id or answer not in ("A", "B", "C", "D"):
                raise ValueError
        except (UnicodeDecodeError, ValueError):
            self.send_error(400, "Invalid answer")
            return
        try:
            self.state.set_answer(question_id, answer)
        except OSError:
            self.send_error(500, "Could not save the answer")
            return
        self.send_json({"status": "success"})


def run_human_eval_server(
    items: list[QuestionItem], path: Path, list_name: str, *, resume: bool, data_root: Path, profile: str, fingerprints: dict[str, str]
) -> set[str]:
    state = EvalState(items, path, resume=resume, data_root=data_root, profile=profile, fingerprints=fingerprints)
    handler = partial(HumanEvalHandler, state=state)
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        print(f"Human evaluation ({list_name}): http://127.0.0.1:{server.server_port}")
        print("Press Ctrl+C to finish and save the evaluation summary.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return set(state.answers)
