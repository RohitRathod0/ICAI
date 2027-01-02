"""The reply of a fake LLM for the check after the answer (verify.py): every item passes, except those named in bad."""
import json
import re


def reply(messages, bad=("Section 999",), not_covered=()) -> dict:
    listed = re.findall(r"^C(\d+): (.*) \(S\d+(?:, S\d+)*\)$", messages[1]["content"].split("ITEMS:\n")[1], re.M)
    items = [{"c": int(i), "about": "", "kind": "rule" if name in bad else "other", "source": 0, "quote": ""} for i, name in listed]
    return {"text": json.dumps({"items": items, "fixes": [], "not_covered": list(not_covered)}), "prompt_tokens": 10,
            "completion_tokens": 5, "seconds": 0.01, "finish_reason": "stop"}
