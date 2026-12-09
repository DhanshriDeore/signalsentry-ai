from pathlib import Path
from collections import Counter

# Automatically locate SIGNALSENTRY_AI root folder
root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
raw_dir = root / "data" / "raw"

print("=" * 60)
print("SIGNALSENTRY AI — RAW DATASET CHECK")
print("=" * 60)
print("Project root :", root)
print("Raw data dir :", raw_dir)

raw_files = [f for f in raw_dir.rglob("*") if f.is_file()] if raw_dir.is_dir() else []
print("Total files  :", len(raw_files))

if not raw_files:
    print("\n[STATUS] data/raw/ is currently EMPTY.")
    print("Next step: Download BUT PPG v2.0.0 from PhysioNet and extract it into data/raw/.")
else:
    ext_counts = Counter(f.suffix.lower() or "<no_ext>" for f in raw_files)
    print("\nFile counts by extension:")
    for ext, count in sorted(ext_counts.items()):
        print(f"  {ext:<10}: {count}")

    print("\nSample files found:")
    for f in sorted(raw_files)[:10]:
        print(" ", f.relative_to(root))