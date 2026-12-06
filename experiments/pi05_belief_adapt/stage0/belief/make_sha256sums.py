import hashlib, os
root = "results/stage0"
rows = []
for sub in ("probe", "belief"):
    base = os.path.join(root, sub)
    for dirpath, _d, files in os.walk(base):
        for fn in sorted(files):
            p = os.path.join(dirpath, fn)
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            rows.append((h.hexdigest(), os.path.relpath(p, ".")))
out = os.path.join(root, "SHA256SUMS.txt")
with open(out, "w") as f:
    for h, p in rows:
        f.write(h + "  " + p + chr(10))
print("hashed files:", len(rows))