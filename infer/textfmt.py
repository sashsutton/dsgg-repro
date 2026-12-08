"""Text format between our clips and the MLLM: prompts, training targets, and the output parser.

Target (paper App. B, frame numbers instead of seconds; plan Decisions):
    [(("person-0", 512, 300), "holding", ("cup/glass/bottle-0", 600, 410), 1, 4),
     (("chair-0", 480, 700), "beneath", ("person-0", 500, 420), 1, 8), ...]
  * one tuple per TRS interval; frame numbers are 1-based and inclusive, matching the "Frame k" labels;
  * (x, y) = centre of the entity's box at the first frame of the interval, in 0-1000 relative
    coordinates (Qwen3-VL's native convention); used later to pick a SAM 3 mask (M4);
  * Action Genome spatial relations above / beneath / behind / in_front_of / on_the_side_of describe the
    object relative to the person ("chair beneath person"), so they are written object-first; `in`
    ("person in doorway") and all other relations are written person-first (measured on AG, plan Surprises).
The parser does not need that table for AG: every AG relation involves the person, so whichever side
names the person is the canonical subject. Output is always canonical (person -> object for AG).
"""
from __future__ import annotations

import re

AG_OBJECT_FIRST = {"above", "beneath", "behind", "in_front_of", "on_the_side_of"}

PROMPT_FT = ("Given the video, generate a python list of tuples in the form of "
             "((subject-id, start-x, start-y), relation, (object-id, start-x, start-y), start_frame, end_frame).")

PROMPT_ZS = """### Task
Analyze the provided video frames and generate a Dynamic Scene Graph representing the interactions.

### Output Format
Return ONLY a Python list of tuples. Each entry must strictly follow this schema:
(subject-id, relation, object-id, start_frame, end_frame)

### Definitions
- subject-id / object-id: the class label of the entity followed by an instance number (e.g., 'person-0', 'cup/glass/bottle-0'). Choose class labels from: {entities}
- relation: the action or spatial predicate. Choose from: {relations}
- start_frame / end_frame: frame numbers (1 to {n}) between which the relation holds.

### Requirements
- Be as comprehensive as possible. Cover all plausible interactions.
- Strictly follow the vocabulary for entity and relation."""


def frame_block(n: int) -> str:
    """User-turn prefix: one <image> placeholder per frame, labelled like the judge prompt."""
    return "".join(f"Frame {k + 1}: <image>\n" for k in range(n))


def _pt(box, size):
    w, h = size
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return min(1000, max(0, round(1000 * cx / w))), min(1000, max(0, round(1000 * cy / h)))


def _box_at(clip, eid, t):
    boxes = clip["entities"][eid]["boxes"]
    if str(t) in boxes:
        return boxes[str(t)]
    later = sorted(int(k) for k in boxes if int(k) >= t) or sorted(int(k) for k in boxes)
    return boxes[str(later[0])]


def target_text(clip: dict, dataset: str, tuples: list[dict] | None = None) -> str:
    """Training target for a clip. `tuples` (default: the clip's GT TRS in stored order) sets content and order."""
    out = []
    for d in (clip["triplets"] if tuples is None else tuples):
        s, o = d["sub"], d["obj"]
        if dataset == "ag" and d["rel"] in AG_OBJECT_FIRST:
            s, o = o, s
        sx, sy = _pt(_box_at(clip, s, d["t0"]), clip["size"])
        ox, oy = _pt(_box_at(clip, o, d["t0"]), clip["size"])
        out.append(f'(("{s}", {sx}, {sy}), "{d["rel"]}", ("{o}", {ox}, {oy}), {d["t0"] + 1}, {d["t1"] + 1})')
    return "[" + ",\n ".join(out) + "]"


_Q = r"""['"]([^'"]+)['"]"""
_N = r"\s*(-?\d+)\s*"
RE_FT = re.compile(rf"\(\s*\(\s*{_Q}\s*,{_N},{_N}\)\s*,\s*{_Q}\s*,\s*\(\s*{_Q}\s*,{_N},{_N}\)\s*,{_N},{_N}\)")
RE_ZS = re.compile(rf"\(\s*{_Q}\s*,\s*{_Q}\s*,\s*{_Q}\s*,{_N},{_N}\)")
_ID = re.compile(r"^(.*?)(?:-(\d+))?$")


def _norm_id(s: str) -> tuple[str, str]:
    m = _ID.match(s.strip())
    cls, k = m.group(1).strip(), m.group(2) or "0"
    return cls, f"{cls}-{k}"


def parse(text: str, dataset: str, n_frames: int, entities: set[str], relations: set[str]) -> tuple[list[dict], dict]:
    """Model text -> canonical ranked tuples. Unknown labels, non-person AG pairs and repeats are dropped and counted."""
    found = []
    for m in RE_FT.finditer(text):
        s, sx, sy, r, o, ox, oy, a, b = m.groups()
        found.append((s, r, o, int(a), int(b), (int(sx), int(sy)), (int(ox), int(oy))))
    fmt = "ft"
    if not found:
        fmt = "zs"
        for m in RE_ZS.finditer(text):
            s, r, o, a, b = m.groups()
            found.append((s, r, o, int(a), int(b), None, None))
    stats = {"matched": len(found), "bad_label": 0, "bad_pair": 0, "duplicate": 0, "format": fmt if found else "none"}
    out, seen = [], set()
    for s, r, o, a, b, sp, op in found:
        (scls, sid), (ocls, oid) = _norm_id(s), _norm_id(o)
        if scls not in entities or ocls not in entities or r not in relations:
            stats["bad_label"] += 1
            continue
        if dataset == "ag":
            if scls != "person" and ocls == "person":
                sid, oid, sp, op = oid, sid, op, sp
            elif scls != "person":
                stats["bad_pair"] += 1
                continue
        t0, t1 = sorted((min(max(a, 1), n_frames) - 1, min(max(b, 1), n_frames) - 1))
        key = (sid, r, oid, t0, t1)
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        d = {"sub": sid, "rel": r, "obj": oid, "t0": t0, "t1": t1, "rank": len(out)}
        if sp is not None:
            d["sub_pt"], d["obj_pt"] = list(sp), list(op)
        out.append(d)
    stats["kept"] = len(out)
    return out, stats
