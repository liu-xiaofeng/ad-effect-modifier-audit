#!/usr/bin/env python3
"""Freeze / verify the P4 main prespecification (WP4, 2026-11-21).

Files (paths are relative to the project folder, the parent of main/):
  main/provenance/prespecified_P4_main_DRAFT.txt  written by the main session. It must contain a block
        FILES TO FREEZE:
          <path>
          <path>
        <blank line>
  main/provenance/prespecified_P4_main.txt     written by freeze(): the draft text, then a line-anchored
                                               'FROZEN YYYY-MM-DD HH:MM' line, the registry sha256, and
                                               'FILES sha256:' lines '  <sha256>  <path>' for every listed path.
  main/provenance/prespecified_P4_main.sha256  sha256 of prespecified_P4_main.txt, written by freeze().

  freeze_p4.py --freeze     freeze once. Refuses if prespecified_P4_main.txt exists, if the draft has no FILES block,
                            or if a listed file is missing.
  freeze_p4.py --verify     print the verify result.
  verify(required=())       used by build_tables_p4.py for the confirmation roles C1 / C2 / E. Stops (SystemExit) unless:
      1. prespecified_P4_main.txt and its .sha256 exist, and the file's sha256 equals the recorded one;
      2. it has a line-anchored FROZEN line;
      3. the registry sha256 recorded in it equals the frozen registry hash and the registry file on disk;
      4. it has at least one 'sha256  path' line, and every such line matches the file on disk;
      5. every path in `required` is among the hashed paths, so the builder cannot run with unfrozen code.
The hash list is read only from the prespecification file itself."""
import hashlib
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path(__file__).resolve().parents[1]
P4 = MAIN.parent                                              # project folder (parent of main/)
PROV = MAIN / "provenance"
DRAFT = PROV / "prespecified_P4_main_DRAFT.txt"
PRE = PROV / "prespecified_P4_main.txt"
PRE_SHA = PROV / "prespecified_P4_main.sha256"
REG = P4.parent / "shared/registry/role_registry.csv"
REG_SHA = "85410cc26f4e7fa93a269f19584fa26139aa94b5447be80a17d210702784572e"
FROZEN_RE = re.compile(r"^FROZEN \d{4}-\d{2}-\d{2} \d{2}:\d{2}\b", re.M)      # line-anchored
REG_RE = re.compile(r"^registry sha256 ([0-9a-f]{64})\s*$", re.M)
HASH_RE = re.compile(r"^\s+([0-9a-f]{64})  (\S.*?)\s*$", re.M)


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p: str) -> Path:
    q = (P4 / p).resolve()
    if P4.resolve() not in q.parents:
        raise SystemExit(f"path outside the project folder: {p}")
    return q


def listed_files(text: str) -> list[str]:
    m = re.search(r"^FILES TO FREEZE:\s*\n((?:[ \t]+\S.*\n?)+)", text, re.M)
    if not m:
        raise SystemExit("draft has no 'FILES TO FREEZE:' block")
    return [ln.strip() for ln in m.group(1).splitlines() if ln.strip()]


def freeze():
    if PRE.exists():
        raise SystemExit("already frozen: prespecified_P4_main.txt exists")
    if not DRAFT.exists():
        raise SystemExit(f"no draft: {DRAFT}")
    reg = sha_file(REG)
    if reg != REG_SHA:
        raise SystemExit("registry sha256 mismatch")
    text = DRAFT.read_text().rstrip("\n")
    files = listed_files(text)
    missing = [f for f in files if not rel(f).is_file()]
    if missing:
        raise SystemExit(f"listed files missing: {missing}")
    lines = [text, "", f"FROZEN {time.strftime('%Y-%m-%d %H:%M', time.localtime())}", f"registry sha256 {reg}",
             "FILES sha256:"] + [f"  {sha_file(rel(f))}  {f}" for f in files]
    PRE.write_text("\n".join(lines) + "\n")
    PRE_SHA.write_text(f"{sha_file(PRE)}  main/provenance/prespecified_P4_main.txt\n")
    print(f"frozen: {len(files)} files; prespecification sha256 {sha_file(PRE)[:16]}")


def verify(required=()):
    if not PRE.exists():
        raise SystemExit("P4 prespecification not frozen (main/provenance/prespecified_P4_main.txt missing): "
                         "confirmation roles are not allowed")
    if not PRE_SHA.exists():
        raise SystemExit("prespecified_P4_main.sha256 missing: confirmation roles are not allowed")
    if PRE_SHA.read_text().split()[0] != sha_file(PRE):
        raise SystemExit("prespecified_P4_main.txt changed after the freeze (sha256 mismatch)")
    text = PRE.read_text()
    if not FROZEN_RE.search(text):
        raise SystemExit("prespecification has no FROZEN line: confirmation roles are not allowed")
    m = REG_RE.search(text)
    if not m or m.group(1) != REG_SHA or sha_file(REG) != REG_SHA:
        raise SystemExit("registry sha256 missing or mismatched")
    hashed = {p: h for h, p in HASH_RE.findall(text)}
    if not hashed:
        raise SystemExit("prespecification lists no file hashes")
    bad = [p for p, h in hashed.items() if not rel(p).is_file() or sha_file(rel(p)) != h]
    if bad:
        raise SystemExit(f"frozen files changed or missing: {bad}")
    absent = [r for r in required if r not in hashed]
    if absent:
        raise SystemExit(f"files required by the builder are not frozen: {absent}")
    return True


if __name__ == "__main__":
    if "--freeze" in sys.argv:
        freeze()
    elif "--verify" in sys.argv:
        print("verify:", verify())
    else:
        print(__doc__)
