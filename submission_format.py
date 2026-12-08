"""Shared checks for the identification file included in the three-file submission."""

import json


def parse_info(raw):
    """Parse UTF-8 JSON containing just the student's nonempty name and student ID."""
    def unique_keys(items):
        if len(items) != len(dict(items)):
            raise ValueError("submission_info.json contains a duplicate key.")
        return dict(items)

    try:
        info = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Save submission_info.json as a UTF-8 JSON object.") from exc
    if type(info) is not dict or set(info) != {"student_id", "name"}:
        raise ValueError('submission_info.json must contain exactly "student_id" and "name".')
    for key in ("student_id", "name"):
        value = info[key]
        if not isinstance(value, str) or not value.strip() or value.strip() == "YOUR_" + key.upper():
            raise ValueError(f"Enter your own {key} as a nonempty string in submission_info.json.")
    return {key: info[key].strip() for key in ("student_id", "name")}
