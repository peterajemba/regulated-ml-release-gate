"""Hash-chained release record.

Each entry names a model version (the hash of its manifest), its parent, the
anchor it was compared with, the hash of the test set used, the claims
checked and their results, and the error rate spent. Each entry carries the
hash of the entry before it, so changing any past entry breaks every later
link (Haber and Stornetta 1991). A verifier can rebuild each version from
its manifest and rerun the gate to confirm the recorded results."""
import json

from build import canon, sha

GENESIS = "0" * 64


def append(log, entry):
    prev = log[-1]["entry_hash"] if log else GENESIS
    body = dict(entry, prev_hash=prev)
    body["entry_hash"] = sha({k: v for k, v in body.items() if k != "entry_hash"})
    log.append(body)
    return body


def verify_chain(log):
    prev = GENESIS
    for i, e in enumerate(log):
        if e["prev_hash"] != prev:
            return False, i
        h = sha({k: v for k, v in e.items() if k != "entry_hash"})
        if h != e["entry_hash"]:
            return False, i
        prev = e["entry_hash"]
    return True, None


def save(log, path):
    with open(path, "w") as fh:
        for e in log:
            fh.write(canon(e) + "\n")


def load(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]
