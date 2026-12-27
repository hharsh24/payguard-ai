"""Search the written guidelines: the "retrieval" in retrieval-augmented generation (RAG).

The guidelines are cut into sections. A question is compared with every section using
TF-IDF, which gives weight to words that are rare in the other sections. The best sections go
to the language model, which answers from them and names the ones it used.

This matches words, not meaning. Many RAG systems use embeddings from a neural network for
that. TF-IDF needs no download and no API call, and `run_evaluation.py --system search`
measures how often it finds the right section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from payguard.config import ROOT

GUIDELINES_DIR = ROOT / "guidelines"
_HEADING = re.compile(r"^## ([A-Z]+-\d+) (.+)$", flags=re.MULTILINE)


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    document: str
    text: str


def load_sections(folder: Path = GUIDELINES_DIR) -> list[Section]:
    sections = []
    for file in sorted(Path(folder).glob("*.md")):
        text = file.read_text(encoding="utf-8")
        found = list(_HEADING.finditer(text))
        if not found:
            continue  # the README has no sections
        document = text.splitlines()[0].lstrip("# ").strip()
        for match, following in zip(found, found[1:] + [None]):
            body = text[match.end():following.start() if following else len(text)]
            sections.append(Section(match[1], match[2], document, " ".join(body.split())))
    return sections


class GuidelineSearch:
    def __init__(self, sections: list[Section] | None = None):
        self.sections = sections or load_sections()
        # Single words and pairs of words. The title and document name count as well.
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(
            f"{s.document} {s.title} {s.title} {s.text}" for s in self.sections)

    def search(self, query: str, count: int = 3) -> list[tuple[Section, float]]:
        """The best matching sections with their similarity, best first."""
        similarity = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        best = similarity.argsort(kind="stable")[::-1][:count]
        return [(self.sections[i], float(similarity[i])) for i in best if similarity[i] > 0]
