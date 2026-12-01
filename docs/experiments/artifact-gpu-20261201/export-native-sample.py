"""Read-only, bounded sampling of raw Rust artifacts in a native ZFS CAS.

No store opens, index writes, permissions changes or daemon stops. The output
contains raw copies and pair manifests, not modified live blobs. Rlib families
use archive member names; rmeta candidate pairing is explicitly heuristic.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import stat
import subprocess

RLIB = re.compile(rb"([A-Za-z0-9_]+)-[0-9a-f]{16}\.[^/\n]{1,250}\.rcgu\.o")
WORDS = re.compile(rb"[A-Za-z_][A-Za-z0-9_]{5,63}")
HEX = re.compile(r"[0-9a-f]{64}")
MIB = 1024 * 1024
MAX_BLOB = 12 * MIB


def inspect(path):
    try:
        with path.open("rb") as f:
            s = os.fstat(f.fileno())
            if not stat.S_ISREG(s.st_mode) or not 512 <= s.st_size <= MAX_BLOB:
                return None
            magic = f.read(8)
            kind = None
            family = None
            if magic.startswith(b"rust\0\0\0"):
                kind = "rmeta"
            elif magic == b"!<arch>\n":
                # Skip even large symbol tables by seeking to subsequent
                # archive headers. Bound the total long-name table read.
                pos = 8
                for _ in range(32):
                    if pos + 60 > s.st_size:
                        break
                    f.seek(pos)
                    h = f.read(60)
                    if len(h) != 60 or h[58:] != b"`\n":
                        break
                    try:
                        size = int(h[48:58].strip())
                    except ValueError:
                        break
                    if size < 0 or pos + 60 + size > s.st_size:
                        break
                    name = h[:16].strip()
                    if name == b"//":
                        names = f.read(min(size, MIB))
                        match = RLIB.search(names)
                        if match:
                            family = match.group(1).decode("ascii")
                    if name == b"lib.rmeta/":
                        kind = "rlib"
                        break
                    pos += 60 + size + size % 2
            if kind is None:
                return None
            return dict(path=str(path), size=s.st_size, mtime=s.st_mtime_ns,
                        kind=kind, family=family)
    except (OSError, ValueError):
        return None


def sketch(row):
    # Small, shift-tolerant token sketch used only to discover candidates.
    # It is not a content identity and must not authorize reuse of any byte.
    hashes = set()
    try:
        with open(row["path"], "rb") as f:
            span = min(8192, row["size"])
            for i in range(4):
                f.seek((row["size"] - span) * i // 3)
                for token in WORDS.findall(f.read(span)):
                    hashes.add(int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "little"))
    except OSError:
        return set()
    return set(sorted(hashes)[:96])


def rmeta_candidates(rows):
    index = collections.defaultdict(list)
    sketches = []
    # Bound discovery cost; selection is deterministic by content ID path.
    for i, row in enumerate(rows):
        hashes = sketch(row)
        sketches.append(hashes)
        for h in hashes:
            index[h].append(i)
    choices = []
    for i, row in enumerate(rows):
        scores = collections.Counter()
        for h in sketches[i]:
            matches = index[h]
            if len(matches) > 64:
                continue
            for j in matches:
                if j == i:
                    continue
                other = rows[j]
                if max(row["size"], other["size"]) > 2 * min(row["size"], other["size"]):
                    continue
                scores[j] += 1
        if not scores:
            continue
        j, overlap = max(scores.items(), key=lambda t: (t[1], -abs(rows[t[0]]["size"]-row["size"]), -t[0]))
        if overlap >= 8 and i < j:
            choices.append((row, rows[j], "token-sketch", overlap))
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blob_root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--owner", default="jan")
    parser.add_argument("--limit-mib", type=int, default=512)
    parser.add_argument("--pairs", type=int, default=120)
    args = parser.parse_args()
    if args.limit_mib <= 0 or args.pairs <= 0:
        parser.error("limits must be positive")
    account = pwd.getpwnam(args.owner)
    if os.getuid() not in (0, account.pw_uid):
        parser.error("run as root or as the output owner")
    rows = []
    scanned = 0
    # Native physical paths are blobs/<two hex>/<62 hex>.
    for shard in sorted(args.blob_root.iterdir()):
        if shard.is_symlink() or not shard.is_dir() or not re.fullmatch(r"[0-9a-f]{2}", shard.name):
            continue
        for path in sorted(shard.iterdir()):
            if path.is_symlink() or not HEX.fullmatch(shard.name + path.name):
                continue
            scanned += 1
            r = inspect(path)
            if r:
                r["cas_id"] = shard.name + path.name
                rows.append(r)
    groups = collections.defaultdict(list)
    for row in rows:
        if row["kind"] == "rlib" and row["family"]:
            groups[row["family"]].append(row)
    choices = []
    for group in groups.values():
        group.sort(key=lambda r: (r["mtime"], r["cas_id"]))
        if len(group) < 2:
            continue
        b = group[-1]
        a = min(group[:-1], key=lambda r: (abs(r["size"] - b["size"]), -r["mtime"]))
        choices.append((a, b, "archive-family", None))
    # Sample rmeta candidates evenly over log-size buckets, without assuming
    # that the raw metadata header exposes a crate name.
    buckets = collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "rmeta":
            buckets[r["size"].bit_length()].append(r)
    metas = []
    for group in buckets.values():
        count = min(256, len(group))
        metas.extend(group[len(group)*i//count] for i in range(count))
    choices.extend(rmeta_candidates(metas))
    choices = [(a,b,method,score) if a["mtime"]<=b["mtime"] else (b,a,method,score)
               for a,b,method,score in choices]
    # Round-robin size/type buckets so the export does not consist only of the
    # largest libraries or tiny metadata files.
    pair_buckets = collections.defaultdict(collections.deque)
    for a,b,method,score in sorted(choices,key=lambda p:(p[1]["size"],p[1]["cas_id"])):
        pair_buckets[(b["kind"],b["size"].bit_length())].append((a,b,method,score))
    args.destination.mkdir(mode=0o700,parents=False,exist_ok=False)
    result = []
    used = 0
    seen = set()
    while len(result)<args.pairs and any(pair_buckets.values()):
        for key in sorted(pair_buckets):
            q=pair_buckets[key]
            if not q or len(result)>=args.pairs:
                continue
            a,b,method,score=q.popleft()
            if a["cas_id"] in seen or b["cas_id"] in seen or a["size"]+b["size"]+used>args.limit_mib*MIB:
                continue
            try:
                raw=[Path(r["path"]).read_bytes() for r in (a,b)]
            except OSError:
                continue
            if any(len(x)!=r["size"] for x,r in zip(raw,(a,b))) or raw[0]==raw[1]:
                continue
            n=len(result)
            entry=dict(pair=n,kind=b["kind"],family=b["family"],method=method,score=score)
            for label,r,x in zip(("base","target"),(a,b),raw):
                p=args.destination/f"{n}-{label}.bin"
                with p.open("xb") as f:
                    f.write(x)
                os.chmod(p,0o600)
                if os.getuid()==0:
                    os.chown(p,account.pw_uid,account.pw_gid)
                entry[label]=str(p)
                entry[label+"_id"]=r["cas_id"]
                entry[label+"_bytes"]=len(x)
                entry[label+"_sha256"]=hashlib.sha256(x).hexdigest()
            entry["zstd3"]=len(subprocess.check_output(["zstd","-3","-q","-c"],input=raw[1]))
            result.append(entry)
            used+=sum(map(len,raw))
            seen.update((a["cas_id"],b["cas_id"]))
    for name,data in [
        ("manifest.json",json.dumps(result,indent=2)),
        ("manifest.tsv","".join(f"{r['base']}\t{r['target']}\t{r['zstd3']}\n" for r in result)),
    ]:
        p=args.destination/name
        p.write_text(data)
        os.chmod(p,0o600)
        if os.getuid()==0:
            os.chown(p,account.pw_uid,account.pw_gid)
    if os.getuid()==0:
        os.chown(args.destination,account.pw_uid,account.pw_gid)
    print(json.dumps(dict(scanned=scanned,recognized=len(rows),candidate_pairs=len(choices),
                          exported=len(result),bytes=used,counts=collections.Counter(r["kind"] for r in result))))
    if not result:
        raise SystemExit("no usable raw Rust candidate pairs")


if __name__=="__main__":
    main()
