import re

from manimgpt.config import ManimGPTError

CODE_FENCE = re.compile(r"^ {0,3}```[ \t]*(?P<lang>\w*)[ \t]*\r?\n(?P<code>.*?)^ {0,3}```[ \t]*\r?$",
                        re.MULTILINE | re.DOTALL)

# Keep short Python idioms available, but penalize long repeated code across lines.
CODE_SAMPLING_ARGS = (
    "--dry-multiplier", "0.8", "--dry-allowed-length", "8",
    "--dry-penalty-last-n", "1024", "--dry-sequence-breaker", "none",
)


def scene_messages(prompt: str, manim_version: str, variant: str) -> list[dict[str, str]]:
    if not prompt.strip():
        raise ManimGPTError("Provide a nonempty scene prompt")
    messages = [{"role": "user", "content": prompt}]
    if variant == "improved":
        messages.insert(0, {"role": "system", "content": (
            f"Write one complete, concise Python scene for Manim Community Edition {manim_version}. "
            "Follow the exact mathematical request. To graph a function, call Axes.plot with a lambda "
            "for the requested formula and choose axis ranges that show the curve. "
            "Use self.play to animate. Use MathTex with raw LaTeX strings for all equations, and Text for prose. "
            "Return only Python with imports and one Scene subclass with construct(self). Use no external files."
        )})
    return messages


def extract_source(reply: str) -> str:
    blocks = list(CODE_FENCE.finditer(reply))
    if not blocks and not reply.lstrip().startswith("```"):
        return reply.rstrip() + "\n"
    if len(blocks) == 1 and blocks[0]["lang"].lower() in {"", "py", "python"}:
        return blocks[0]["code"].rstrip() + "\n"
    raise ManimGPTError("Expected one complete Python code block or bare Python source")


def reached_token_limit(inference: dict) -> bool:
    return inference["finish_reason"] == "limit" or bool(inference["context_truncated"])


def generation_passed(checks: dict, truncated: bool) -> bool:
    return bool(checks.get("syntax_valid") and checks.get("scene_classes")) and not truncated
