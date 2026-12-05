#!/usr/bin/env python3
"""Copy the tested core sources into the Unity package (UPM cannot reference files outside its folder).

Run after editing core/PinchDrop.Core/*.cs:  python3 tools/sync_core.py
"""
import pathlib, shutil, sys

root = pathlib.Path(__file__).resolve().parents[1]
src = root / "core" / "PinchDrop.Core"
dst = root / "unity" / "PinchDrop" / "Core"
dst.mkdir(parents=True, exist_ok=True)
n = 0
for f in sorted(src.glob("*.cs")):
    target = dst / f.name
    if not target.exists() or target.read_bytes() != f.read_bytes():
        shutil.copy2(f, target)
        n += 1
        print(f"updated {target.relative_to(root)}")
print(f"{n} file(s) updated")
