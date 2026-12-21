"""Field-level changes to an editable plan and local name ideas."""

import random
import re
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter

from .story import Name

type Form = dict[str, Any]
type Path = tuple[str | int, ...]

PARTS = {
    "person": (
        "Alba Ravi Nell Idris Etta Basil Cora Nuri June Kit Ren Oona Leif Inez Mina Oren Tess Petra Suri Tomas Anya Otis Jae Amos",
        "Ward Baek Bell Sato Kaur Adu Moreno Flores Park Chen Mensah Silva Tran Reed Ellis Okafor Shah Dunn Ito Rocha Singh Vale",
    ),
    "place": (
        "Alder Salt Red Pine High Briar Ash Ember Mist Rain Stone Wren Frost Silver Crow Thorn Sun Black Wind Oak Grey Moss",
        "wick ford bay haven hill ridge vale shore wood field bridge fall brook point gate crest port mere hollow bend",
    ),
    "thing": (
        "Amber Lost Copper Seventh Midnight Hollow Last Winter Brass Blue Broken Coral Quiet Iron Paper Glass Silent Ivory Hidden Storm",
        "Key Compass Bell Seal Crown Lantern Knife Mirror Anchor Letter Gate Engine Needle Song Map Locket Ledger Clock Coin Mask",
    ),
}


def inspire(category: str, excluded: list[str]) -> str:
    if category not in PARTS:
        raise ValueError("Choose person, place or thing.")
    first, last = PARTS[category]
    used = {word.casefold() for word in excluded}
    join = "" if category == "place" else " "
    names = [a + join + b for a in first.split() for b in last.split()]
    return random.choice([name for name in names if name.casefold() not in used])


@dataclass(frozen=True)
class Change:
    path: Path
    before: str
    after: str
    required: bool = False

    @property
    def label(self) -> str:
        return " › ".join(
            str(k + 1) if isinstance(k, int) else k.replace("_", " ")
            for k in self.path
            if k != "outline"
        ).capitalize()

    def apply(self, form: Form) -> None:
        parent: Any = form
        for key in self.path[:-1]:
            parent = parent[key]
        if parent[self.path[-1]] != self.before:
            raise ValueError("This field changed. Review a fresh suggestion.")
        parent[self.path[-1]] = self.after


def text_fields(data: Any, path: Path = ()) -> dict[Path, str]:
    if isinstance(data, str):
        return {path: data}
    result = {}
    if isinstance(data, (list, dict)):
        for key, value in data.items() if isinstance(data, dict) else enumerate(data):
            result.update(text_fields(value, (*path, key)))
    return result


def rename(form: Form, old: str, new: str) -> list[Change]:
    if form.get("branch"):
        raise ValueError("The copied opening fixes the catalog.")
    TypeAdapter(Name).validate_python(new, strict=True)
    names = [item["name"] for item in form["outline"]["entities"]]
    if not old or names.count(old) != 1:
        raise ValueError("Choose one existing name with the exact spelling.")
    if new == old or any(n != old and n.casefold() == new.casefold() for n in names):
        raise ValueError("Choose a different, unused name.")
    # Match the longest catalog entry first so 'harbor chart' survives renaming 'harbor'.
    alternatives = "|".join(
        re.escape(n) for n in sorted(filter(bool, names), key=len, reverse=True)
    )
    pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)")
    changes = []
    for path, value in text_fields(form).items():
        if path[0] not in {"premise", "outline"} or path[-1] == "kind":
            continue
        required = path[-1] in {"name", "viewpoint", "place"} or "viewpoints" in path
        if required:
            updated = new if value == old else value
        else:
            updated = pattern.sub(lambda match: new if match[0] == old else match[0], value)
        if value != updated:
            changes.append(Change(path, value, updated, required))
    return changes
