"""Shared feature contract with web/app/rank.ts. No dates, IDs or captions as features."""

import re
from collections import Counter, defaultdict
from math import log

import numpy as np

FEATURES = [
    "log_bm25",
    "semantic",
    "term_coverage",
    "name_coverage",
    "code_coverage",
    "missing_code",
]


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def codes(tokens):
    return [t for t in tokens if len(t) >= 4 and re.search(r"[0-9]", t) and re.search("[a-z]", t)]


def top(scores, k):
    return np.argsort(-scores, kind="stable")[:k]


class Catalog:
    def __init__(self, docs, vectors):
        if len(vectors) != len(docs) or not np.isfinite(vectors).all():
            raise ValueError("Invalid index")
        self.docs = docs
        self.vectors = vectors
        self.names = [set(words(d["name"])) for d in docs]
        self.terms = [Counter(words(d["name"] + " " + d["text"])) for d in docs]
        lengths = np.array([sum(x.values()) for x in self.terms])
        postings = defaultdict(list)
        for i, row in enumerate(self.terms):
            for t, freq in row.items():
                postings[t].append((i, freq))
        self.inv = {}
        scale = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
        for t, ps in postings.items():
            ix, tf = np.array(ps).T
            self.inv[t] = (ix, log((1 + len(docs)) / (len(ps) + 0.5)) * tf * 2.2 / (tf + scale[ix]))

    def candidates(self, q, vector):
        unique = list(dict.fromkeys(words(q)))
        if not unique:
            raise ValueError("No searchable terms")
        identifiers = codes(unique)
        bm = np.zeros(len(self.docs))
        for term in unique:
            if term in self.inv:
                ix, weights = self.inv[term]
                bm[ix] += weights
        sem = np.einsum("ij,j->i", self.vectors, vector)
        chosen = np.union1d(top(bm, 20), top(sem, 20))
        features = []
        for i in chosen:
            found = sum(t in self.terms[i] for t in identifiers)
            features.append(
                [
                    np.log1p(bm[i]),
                    sem[i],
                    sum(t in self.terms[i] for t in unique) / len(unique),
                    sum(t in self.names[i] for t in unique) / len(unique),
                    found / max(1, len(identifiers)),
                    float(found < len(identifiers)),
                ]
            )
        return chosen, np.array(features), bm, sem

    def rank(self, q, vector, params):
        ix, x, bm, sem = self.candidates(q, vector)
        score = x @ np.array(params["weights"]) + params["bias"]
        terms = words(q)
        return [
            {
                "id": self.docs[ix[j]]["id"],
                "score": round(float(score[j]), 5),
                "bm25": round(float(bm[ix[j]]), 4),
                "cosine": round(float(sem[ix[j]]), 4),
                "matched": [t for t in dict.fromkeys(terms) if t in self.terms[ix[j]]],
                "missing_codes": [t for t in codes(terms) if t not in self.terms[ix[j]]],
            }
            for j in top(score, 5)
        ]
