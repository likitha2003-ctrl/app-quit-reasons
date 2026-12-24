"""Label the same 400 reviews yourself: python -m app_quit_reasons.label_cli

Type the letters of every type that fits, or press Enter for none. Type q to stop; it carries on
from the same place next time. Results go to labels/human.csv.
"""

import csv
from pathlib import Path

from .classify import TYPES
from .load import labelling_sample

OUT = Path("labels/human.csv")


def main() -> None:
    done = set()
    if OUT.exists():
        with OUT.open(encoding="utf-8") as f:
            done = {int(r["uid"]) for r in csv.DictReader(f)}
    else:
        OUT.write_text("uid,split,types,labelled_by\n", "utf-8")
    keys = dict(zip("abcdefghij", TYPES, strict=True))
    for i, (uid, text) in enumerate(labelling_sample()):
        if uid in done:
            continue
        print(f"\n--- {i + 1}/400\n{text}\n")
        print("  ".join(f"{k}={name}" for k, name in keys.items()))
        while True:
            answer = input("> ").strip().lower().replace(" ", "")
            if answer == "q":
                return
            if set(answer) <= set(keys):
                break
            print("letters a to j only")
        types = "|".join(keys[k] for k in keys if k in answer)
        with OUT.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow([uid, "train" if i < 200 else "test", types, "person"])


if __name__ == "__main__":
    main()
