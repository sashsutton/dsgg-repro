"""Contact sheet of a clip's frames with GT boxes, to check frame/box alignment by eye.

Usage: python scripts/overlay.py --dataset ag --clip "AG/001YG.mp4#0" --out /tmp/sheet.jpg
"""
import argparse
import pathlib
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.common import DATA, read_jsonl  # noqa: E402


def frame_path(dataset, clip, f):
    stem = str(f).split(".")[0] if dataset == "ag" else f"{int(f):06d}"
    return DATA / dataset / "frames" / clip["video"] / f"{stem}.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    clip = next(c for s in ("train", "val", "test") for c in read_jsonl(DATA / "processed" / a.dataset / f"{s}.jsonl")
                if c["clip_id"] == a.clip)
    tiles = []
    for t, f in enumerate(clip["frames"]):
        im = Image.open(frame_path(a.dataset, clip, f)).convert("RGB")
        d = ImageDraw.Draw(im)
        for eid, e in clip["entities"].items():
            box = e["boxes"].get(str(t))
            if box:
                col = "red" if e["cls"] == "person" else "lime"
                d.rectangle(box, outline=col, width=3)
                d.text((box[0] + 3, box[1] + 3), eid, fill=col)
        d.text((5, 5), f"t={t} frame={f}", fill="yellow")
        tiles.append(im.resize((im.width * 240 // im.height, 240)))
    w = sum(t.width for t in tiles[:4])
    sheet = Image.new("RGB", (w, 240 * ((len(tiles) + 3) // 4)))
    x = y = 0
    for i, t in enumerate(tiles):
        if i and i % 4 == 0:
            x, y = 0, y + 240
        sheet.paste(t, (x, y))
        x += t.width
    sheet.save(a.out)
    rel = [(d["sub"], d["rel"], d["obj"], d["t0"], d["t1"]) for d in clip["triplets"]][:12]
    print(a.out, rel)


if __name__ == "__main__":
    main()
