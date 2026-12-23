from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ParseResult:
    parsed_answer: str | None
    parse_method: str
    error_type: str


_LETTER = re.compile(r"[A-D]", re.IGNORECASE)
_FINAL = re.compile(r"^Final Answer:[ 	]*(.*)$", re.IGNORECASE | re.MULTILINE)


def parse_multiple_choice(response: str, *, thinking: bool = False) -> ParseResult:
    text = response.strip()
    if thinking:
        finals = _FINAL.findall(text)
        if len(finals) != 1 or not _FINAL.fullmatch(text.splitlines()[-1]):
            return ParseResult(None, "invalid", "ambiguous" if len(finals) > 1 else "no_parse")
        text = finals[0].strip()
    if _LETTER.fullmatch(text):
        return ParseResult(text.upper(), "final_answer" if thinking else "answer_letter", "none")
    return ParseResult(None, "invalid", "no_parse")
