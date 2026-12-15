"""Bind each output file to the exact unformatted template used by its worker."""

from hashlib import sha256
import json
from pathlib import Path

GEMINI_RETRY_DELAYS = (60, 120)


def prompt_settings(module, model, ratio, template):
    return {
        "script": module.rsplit(".", 1)[-1],
        "model": model,
        "ratio": ratio,
        "template_sha256": sha256(template.encode("utf-8")).hexdigest(),
        "template": template,
    }


def check_prompt(output, settings, *, create=True):
    output = Path(output).resolve()
    snapshot = output.with_name(output.name + ".prompt.json")
    if not snapshot.exists():
        if output.exists() and output.stat().st_size:
            raise ValueError(f"Missing prompt snapshot for {output}. Use a new output path.")
        if not create:
            return
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open("x", encoding="utf-8") as stream:
            json.dump(settings, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        return
    if json.loads(snapshot.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"Prompt or settings differ from {snapshot}. Use a new output path.")
