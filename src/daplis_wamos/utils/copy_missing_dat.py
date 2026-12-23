"""Copy the .dat files a merged folder is missing from its source folders."""

import os
import re
import shutil
import time
from pathlib import Path

# Same layout as config.json: base_dir is absolute and every folder below hangs
# off it; an absolute folder name bypasses base_dir.
base_dir = "/home/kulkoser"
source_folders = [
    "2026.06.24",
    "2026.06.26",
    "2026.06.29",
    "2026.07.01",
    "2026.07.03",
]
merged_folder = "2026.06-07 BB HBT 25 ns"

dry_run = True  # True: only report what would be copied; set False to copy
recopy_incomplete = True  # recopy a merged file whose size differs from its source

# The file's number is the LAST group of digits in its name:
# run_0042.dat -> 42, scan2_00017.dat -> 17
NUM_RE = re.compile(r"(\d+)(?!.*\d)")


def resolve(folder):
    """Return the folder as an absolute Path under base_dir; fail if absent."""
    if not os.path.isabs(base_dir):
        raise ValueError(f"base_dir must be an absolute path, got '{base_dir}'")
    path = Path(folder) if os.path.isabs(folder) else Path(base_dir) / folder
    if not path.is_dir():
        raise FileNotFoundError(f"Not a folder: {path}")
    return path


def dat_files(folder):
    """Map the number in each .dat file's name to its Path."""
    found = {}
    for f in sorted(folder.iterdir()):
        if not (f.is_file() and f.suffix.lower() == ".dat"):
            continue
        m = NUM_RE.search(f.stem)
        if m is None:
            print(f"  (no number in name, skipped: {f.name})")
            continue
        n = int(m.group(1))
        if n in found:
            print(f"  (number {n} appears twice: {found[n].name}, {f.name})")
        found[n] = f
    return found


def as_ranges(nums):
    """Format numbers as ranges: [1,2,3,7,9,10] -> '1-3, 7, 9-10'."""
    nums = sorted(nums)
    if not nums:
        return "(none)"
    parts = []
    start = prev = nums[0]
    for n in nums[1:] + [None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        parts.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = n
    return ", ".join(parts)


sources = [resolve(f) for f in source_folders]
merged = resolve(merged_folder)

data = {}
for d in sources + [merged]:
    data[d] = dat_files(d)
    print(f"{d}: {len(data[d])} .dat files, numbers {as_ranges(data[d])}")


# Which source folder holds each number. A number in more than one source is
# ambiguous, so it is reported and not copied.
seen = {}
for d in sources:
    for n in data[d]:
        seen.setdefault(n, []).append(d)
shared = {n: ds for n, ds in seen.items() if len(ds) > 1}
if shared:
    print(f"\nWARNING: {len(shared)} numbers in more than one source, not copied:")
    for n in sorted(shared):
        print(f"  {n}: {', '.join(str(d) for d in shared[n])}")

to_copy = []  # (source file, destination file)
incomplete = []  # merged copies whose size differs from the source
missing = {d: [] for d in sources}
for n, ds in sorted(seen.items()):
    if n in shared:
        continue
    src = data[ds[0]][n]
    dst = data[merged].get(n)
    if dst is None:
        to_copy.append((src, merged / src.name))
        missing[ds[0]].append(n)
    elif dst.stat().st_size != src.stat().st_size:
        incomplete.append((src, dst))

print(f"\nMissing from merged: {len(to_copy)}")
for d in sources:
    print(f"  {d.name}: {len(missing[d])} of {len(data[d])}, {as_ranges(missing[d])}")

if incomplete:
    print(f"\nSize differs from the source (broken copy?): {len(incomplete)}")
    for src, dst in incomplete:
        print(f"  {dst.name}: {dst.stat().st_size} B, source {src.stat().st_size} B")
        # Only overwrite a file of the same name: a differently named file with
        # the same number may be a different measurement.
        if recopy_incomplete and src.name == dst.name:
            to_copy.append((src, dst))

extra = sorted(set(data[merged]) - set(seen))
if extra:
    print(f"\nIn merged but in no source folder: {as_ranges(extra)}")

need = sum(src.stat().st_size for src, _ in to_copy)
free = shutil.disk_usage(merged).free
print(f"\nTo copy: {len(to_copy)} files, {need / 1e9:.2f} GB ({free / 1e9:.2f} GB free)")
if need > free:
    raise OSError("Not enough free space in the merged folder")


def copy_file(src, dst):
    """Copy to a hidden .part file, check its size, then rename it into place.

    An interrupted copy leaves only the .part file, never a truncated .dat
    that would later count as present. copyfile copies the contents only:
    copy2 also copies permissions and times, which fails on some cluster
    file systems.
    """
    tmp = dst.with_name(f".{dst.name}.part")
    shutil.copyfile(src, tmp)
    if tmp.stat().st_size != src.stat().st_size:
        tmp.unlink()
        raise OSError(f"size mismatch after copying {src.name}")
    os.replace(tmp, dst)


failed = []
if dry_run:
    print("dry_run = True: nothing copied")
else:
    # .part files left by an interrupted earlier run of this script
    for stale in merged.glob(".*.dat.part"):
        stale.unlink()
    t0 = time.time()
    for i, (src, dst) in enumerate(to_copy, 1):
        try:
            copy_file(src, dst)
            print(f"[{i}/{len(to_copy)}] {src.parent.name}/{src.name}")
        except OSError as err:
            failed.append((src, err))
            print(f"[{i}/{len(to_copy)}] FAILED {src.parent.name}/{src.name}: {err}")
    print(f"\nCopied {len(to_copy) - len(failed)} of {len(to_copy)} in {time.time() - t0:.0f} s")
    for src, err in failed:
        print(f"  failed: {src}: {err}")

    still_missing = set(seen) - set(shared) - set(dat_files(merged))
    print(f"Still missing from merged: {as_ranges(still_missing)}")
