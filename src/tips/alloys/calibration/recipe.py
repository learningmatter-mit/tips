"""The experimental-level run that fitted a member's adapter: its recorded arguments (args.json)."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from tips.fit import catalog


def recipe_path(pattern: str, member: int) -> Path:
    """The args.json of member ``member``'s run from a pattern with {seed} (42 + member) or {member}."""

    return Path(str(catalog.resolve_value(str(pattern))).format(seed=42 + int(member), member=int(member)))


def recipe_args(pattern: str, member: int) -> argparse.Namespace:
    """The arguments of member ``member``'s run (args.json holds str(value) of every option)."""

    values = {}
    for key, text in json.loads(recipe_path(pattern, member).read_text()).items():
        try:
            values[key] = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            values[key] = text
    return argparse.Namespace(**catalog.resolve_tree(values))
