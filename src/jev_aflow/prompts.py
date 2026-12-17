"""The text sent to models. The wording lives in prompts.yaml; this lists what must be
there and which {placeholders} each template takes, and fails at import if they differ."""

from pathlib import Path
from string import Formatter
from typing import Annotated

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict


def template(*placeholders: str):
    """A string that is filled in with str.format using exactly these placeholders."""

    def check(text: str) -> str:
        found = {name for _, name, _, _ in Formatter().parse(text) if name is not None}
        if found != set(placeholders):
            raise ValueError(
                f"expected placeholders {sorted(placeholders)}, found {sorted(found)}"
            )
        return text

    return Annotated[str, AfterValidator(check)]


class OperatorDescription(BaseModel):
    description: str
    interface: str


class Prompts(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    optimizer_input: template(
        "experience", "score", "graph", "prompt", "operator_description", "log"
    )
    optimizer_custom_use: str  # sent as is: its braces are part of a code example
    optimizer_task: template("type")
    optimizer_fields: dict[str, str]

    experience_none: template("round")
    experience_header: template("score")
    experience_failed: template("modification", "score")
    experience_succeeded: template("modification")
    experience_note: str

    operator_line: template("number", "name", "description", "interface")
    operators: dict[str, OperatorDescription]
    sc_ensemble_qa_interface: str

    starting_prompt_file: str

    answer_generate: template("input")
    answer_generate_fields: dict[str, str]
    sc_ensemble: template("question", "solutions")
    sc_ensemble_qa: template("solutions")
    sc_ensemble_solution: template("letter", "solution")
    sc_ensemble_fields: dict[str, str]
    programmer: template("problem", "analysis", "feedback")
    programmer_feedback: template("code", "output")
    test_reflection: template("problem", "solution", "exec_pass", "test_fail")
    test_ran: str
    test_did_not_run: template("error")
    test_did_not_run_cases: str

    xml_format: template("example")
    code_format: str
    code_format_entry_point: template("function_name")

    hotpotqa_input: template("context", "question")


PROMPTS = Prompts.model_validate(
    yaml.safe_load(Path(__file__).with_name("prompts.yaml").read_text())
)
