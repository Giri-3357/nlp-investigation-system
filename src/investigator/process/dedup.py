"""Step 2.4: exact and near-duplicate detection with MinHash + LSH, written from scratch.

Three levels, as the guide describes:
  1. exact      SHA-256 of the normalised text (identical documents or chunks);
  2. near-dup   MinHash signatures over word 5-gram shingles, locality-sensitive hashing
                (16 bands x 8 rows) to find candidate pairs, then estimated Jaccard >= 0.8;
  3. (semantic duplicates come later, with embeddings, in Step 3.)

Maths in one paragraph. For two shingle sets A and B, the probability that a random hash
function has the same minimum on both equals their Jaccard similarity J = |A n B| / |A u B|.
With 128 hash functions h(x) = (a*x + b) mod p, the share of equal minima estimates J.
LSH splits the signature into b bands of r rows; a pair becomes a candidate if any band
matches completely, which happens with probability 1 - (1 - J^r)^b: about 0.95 at J = 0.8
and 0.06 at J = 0.5 for b = 16, r = 8. Candidates are then checked against the threshold.

Duplicates are linked, never deleted: each group has a canonical member (the earliest
filing), so answers can cite one source and say "also reported in ...".
"""
import csv
import hashlib
import random
import re
import zlib
from collections import defaultdict

import numpy as np

P = (1 << 31) - 1          # Mersenne prime 2^31 - 1: a*x + b stays below 2^63 in uint64
WORD = re.compile(r"\w+")


class MinHasher:
    def __init__(self, n_perm=128, shingle_size=5, seed=42):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, P, n_perm, dtype=np.uint64)
        self.b = rng.integers(0, P, n_perm, dtype=np.uint64)
        self.k = shingle_size
        self.n_perm = n_perm

    def shingles(self, text):
        words = WORD.findall(text.lower())
        if len(words) <= self.k:
            return {" ".join(words)} if words else set()
        return {" ".join(words[i:i + self.k]) for i in range(len(words) - self.k + 1)}

    def signature(self, text, block=20_000):
        """128 minima of (a*x + b) mod p over the 31-bit hashes x of all shingles."""
        sh = self.shingles(text)
        sig = np.full(self.n_perm, P, dtype=np.uint64)
        if not sh:
            return sig
        x = np.fromiter((zlib.crc32(s.encode("utf-8")) & 0x7FFFFFFF for s in sh), dtype=np.uint64, count=len(sh))
        for start in range(0, len(x), block):     # blocks keep memory small for long documents
            part = x[start:start + block]
            sig = np.minimum(sig, ((self.a[:, None] * part[None, :] + self.b[:, None]) % P).min(axis=1))
        return sig


def exact_jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0


def estimated_jaccard(sig_a, sig_b):
    return float(np.mean(sig_a == sig_b))


def candidate_probability(j, bands=16, rows=8):
    """Probability that a pair with Jaccard j shares at least one LSH band."""
    return 1 - (1 - j ** rows) ** bands


def normalised_hash(text):
    return hashlib.sha256(" ".join(WORD.findall(text.lower())).encode("utf-8")).hexdigest()


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)


def near_duplicate_groups(sigs, threshold=0.8, bands=16, rows=8):
    """Group items whose estimated Jaccard >= threshold. sigs: array (n, n_perm).

    Inside each LSH bucket, members are compared with "leaders" (the first member of each
    group found so far) instead of with every other member, so a bucket of 500 identical
    boilerplate paragraphs costs 500 comparisons, not 125,000.
    """
    n = len(sigs)
    if bands * rows != sigs.shape[1]:
        raise ValueError("bands x rows must equal the signature length")
    buckets = defaultdict(list)
    for i in range(n):
        for band in range(bands):
            buckets[(band, sigs[i, band * rows:(band + 1) * rows].tobytes())].append(i)
    uf = UnionFind(n)
    for members in buckets.values():
        if len(members) < 2:
            continue
        leaders = []
        for m in members:
            if leaders:
                sims = (sigs[leaders] == sigs[m]).mean(axis=1)
                best = int(np.argmax(sims))
                if sims[best] >= threshold:
                    uf.union(leaders[best], m)
                    continue
            leaders.append(m)
    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


# ------------------------------------------------------------------ corpus-level runs
def _load_items(store, level):
    """[(item_id, text, sort_key)]: documents or chunks, with a key that puts the earliest filing first."""
    if level == "doc":
        texts = store.document_texts(exclude_formats=("json",))
        meta = {r["doc_id"]: r for r in store.query("SELECT doc_id, filing_date FROM documents")}
        return [(d, t, (meta[d]["filing_date"] or "9999", d)) for d, t in texts.items()]
    rows = store.query(
        "SELECT c.chunk_id, c.body, d.filing_date FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
        "WHERE d.format != 'json'")
    return [(r["chunk_id"], r["body"], (r["filing_date"] or "9999", r["chunk_id"])) for r in rows]


def signatures_for(store, items, level, hasher, log=print):
    """Signatures for all items, reusing cached ones whose text has not changed."""
    cached = {r["item_id"]: (r["content_crc"], r["sig"]) for r in
              store.query("SELECT item_id, content_crc, sig FROM minhash WHERE level = ?", (level,))}
    sigs, new_rows = np.empty((len(items), hasher.n_perm), dtype=np.uint64), []
    for i, (item_id, text, _) in enumerate(items):
        crc = zlib.crc32(text.encode("utf-8"))
        hit = cached.get(item_id)
        if hit and hit[0] == crc:
            sigs[i] = np.frombuffer(hit[1], dtype=np.uint32).astype(np.uint64)
        else:
            sigs[i] = hasher.signature(text)
            new_rows.append((item_id, level, crc, sigs[i].astype(np.uint32).tobytes()))
        step = 100 if level == "doc" else 20000
        if log and (i + 1) % step == 0:
            log(f"  {level}: {i + 1}/{len(items)} signatures")
    with store.conn:
        store.conn.executemany("INSERT OR REPLACE INTO minhash VALUES (?,?,?,?)", new_rows)
    return sigs, len(new_rows)


def find_duplicates(store, level, threshold=0.8, bands=16, rows=8, n_perm=128, log=print):
    """Compute groups for one level ('doc' or 'chunk') and store them in the duplicates table."""
    hasher = MinHasher(n_perm=n_perm)
    items = _load_items(store, level)
    sigs, n_new = signatures_for(store, items, level, hasher, log)
    groups = near_duplicate_groups(sigs, threshold, bands, rows)
    hashes = [normalised_hash(text) for _, text, _ in items]

    out = []
    for gid, members in enumerate(groups, start=1):
        members.sort(key=lambda i: items[i][2])            # earliest filing first
        canon = members[0]
        for m in members:
            out.append((level, items[m][0], gid, items[canon][0],
                        estimated_jaccard(sigs[m], sigs[canon]), int(hashes[m] == hashes[canon])))
    with store.conn:
        store.conn.execute("DELETE FROM duplicates WHERE level = ?", (level,))
        store.conn.executemany("INSERT INTO duplicates VALUES (?,?,?,?,?,?)", out)
    n_dup_items = len(out)
    return {"level": level, "items": len(items), "new_signatures": n_new, "groups": len(groups),
            "items_in_groups": n_dup_items, "share_in_groups": n_dup_items / max(1, len(items)),
            "exact_duplicates": sum(1 for row in out if row[5] and row[1] != row[3])}, items, sigs, groups


# ------------------------------------------------------------------ planted evaluation
def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def perturb(text, kind, rng):
    s = _sentences(text)
    if kind == "identical":
        return text
    if kind == "delete_one_sentence" and len(s) > 2:
        del s[rng.randrange(len(s))]
        return " ".join(s)
    if kind == "change_numbers":
        digits = [m.start() for m in re.finditer(r"\d", text)][:3]
        chars = list(text)
        for i in digits:
            chars[i] = str((int(chars[i]) + 1) % 10)
        return "".join(chars)
    if kind == "swap_two_sentences" and len(s) > 2:
        i, j = rng.sample(range(len(s)), 2)
        s[i], s[j] = s[j], s[i]
        return " ".join(s)
    if kind == "drop_30pct_sentences" and len(s) > 3:
        keep = sorted(rng.sample(range(len(s)), max(1, int(len(s) * 0.7))))
        return " ".join(s[i] for i in keep)
    return text


PERTURBATIONS = ["identical", "change_numbers", "swap_two_sentences", "delete_one_sentence", "drop_30pct_sentences"]


def planted_evaluation(items, n_samples=300, threshold=0.8, bands=16, rows=8, seed=13, min_words=80):
    """Recall on planted near-copies of real chunks, false-positive rate on pairs from different documents.

    A planted copy counts as found when LSH makes it a candidate AND its estimated Jaccard
    reaches the threshold, i.e. exactly what the real pipeline requires.
    """
    rng = random.Random(seed)
    hasher = MinHasher(n_perm=bands * rows)
    pool = [it for it in items if len(it[1].split()) >= min_words]
    if len(pool) < 10:                       # very short corpora: relax the length filter once
        pool = [it for it in items if len(it[1].split()) >= 20]
    if len(pool) < 10:
        return {"skipped": f"only {len(pool)} chunks with enough words for a planted evaluation"}
    sample = rng.sample(pool, min(n_samples, len(pool)))
    results, planted_errors = {}, []
    for kind in PERTURBATIONS:
        found, sims, true_j = 0, [], []
        for _, text, _ in sample:
            copy = perturb(text, kind, rng)
            sa, sb = hasher.signature(text), hasher.signature(copy)
            est = estimated_jaccard(sa, sb)
            candidate = any(np.array_equal(sa[b * rows:(b + 1) * rows], sb[b * rows:(b + 1) * rows]) for b in range(bands))
            found += int(candidate and est >= threshold)
            sims.append(est)
            true_j.append(exact_jaccard(hasher.shingles(text), hasher.shingles(copy)))
            planted_errors.append(abs(est - true_j[-1]))
        results[kind] = {"recall": found / len(sample), "mean_estimated_jaccard": float(np.mean(sims)),
                         "mean_true_jaccard": float(np.mean(true_j))}
    # negatives: random pairs of chunks from different documents
    false_pos, errors = 0, []
    for _ in range(len(sample)):
        (ia, ta, _), (ib, tb, _) = rng.sample(pool, 2)
        if ia.split("::")[0] == ib.split("::")[0]:
            continue
        sa, sb = hasher.signature(ta), hasher.signature(tb)
        est = estimated_jaccard(sa, sb)
        false_pos += int(est >= threshold)
        errors.append(abs(est - exact_jaccard(hasher.shingles(ta), hasher.shingles(tb))))
    results["random_pairs_different_documents"] = {"false_positive_rate": false_pos / max(1, len(errors)),
                                                   "n_pairs": len(errors)}
    # Accuracy of the MinHash estimate, measured where similarity actually varies (planted
    # pairs). On random pairs both values are about 0, so their error says nothing.
    results["estimate_error_mean_abs"] = float(np.mean(planted_errors))
    results["estimate_error_p95_abs"] = float(np.percentile(planted_errors, 95))
    results["lsh_curve"] = {f"{j:.1f}": round(candidate_probability(j, bands, rows), 3)
                            for j in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)}
    return results


def export_pairs_for_labelling(store, path, level="chunk", n=50, seed=13):
    """A random sample of detected duplicate pairs, for measuring precision by hand."""
    rows = store.query("SELECT item_id, canonical_id, similarity FROM duplicates "
                       "WHERE level = ? AND item_id != canonical_id", (level,))
    rng = random.Random(seed)
    sample = rng.sample(rows, min(n, len(rows)))
    text = {}
    if level == "chunk":
        ids = {r["item_id"] for r in sample} | {r["canonical_id"] for r in sample}
        for r in store.query(f"SELECT chunk_id, body FROM chunks WHERE chunk_id IN ({','.join('?' * len(ids))})",
                             tuple(ids)) if ids else []:
            text[r["chunk_id"]] = r["body"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "canonical_id", "estimated_jaccard", "item_text", "canonical_text",
                    "is_duplicate (y/n)"])
        for r in sample:
            w.writerow([r["item_id"], r["canonical_id"], f"{r['similarity']:.2f}",
                        text.get(r["item_id"], "")[:600], text.get(r["canonical_id"], "")[:600], ""])
    return len(sample)
