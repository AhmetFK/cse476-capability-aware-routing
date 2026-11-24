"""Semantic front-end: free-text intent -> capability (CLAUDE.md section 12).

A requester may send an intent ("find the cars in this image") instead of a
capability name. The ingress router maps it to the nearest capability:

* every capability has a few example intents (``TRAIN``); they are embedded and
  averaged into one unit-length centroid per capability;
* an intent is embedded the same way and matched to the centroid with the
  highest cosine similarity; below ``similarity_threshold`` there is no match.

Embeddings come from sentence-transformers (``semantic.model``) when it is
installed and the model can be loaded, otherwise from a character n-gram TF-IDF
model fitted on the examples (robust to unseen word forms such as
"summarise"/"summarize"). The fallback is logged.

``TEST`` holds differently worded intents that are never used for fitting:
they give the held-out matching accuracy and are what the simulated UEs send in
``cap_q_semantic``. ``OUT_OF_DOMAIN`` intents should get no match.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

from capnet.router import CapQ
from capnet.users import Request

if TYPE_CHECKING:
    from capnet.simulation import Simulation

log = logging.getLogger(__name__)

TRAIN: dict[str, tuple[str, ...]] = {
    "vision/object_detection": (
        "find the cars in this image", "detect objects in this photo",
        "locate all pedestrians in the camera frame", "draw bounding boxes around the people",
        "which objects are in this picture", "count the vehicles in this traffic image",
        "spot any obstacles in front of the robot", "identify and locate the animals in the photo"),
    "vision/image_captioning": (
        "describe this image", "write a caption for this photo",
        "what is happening in this picture", "generate a sentence describing the scene",
        "caption the uploaded image", "give me a short description of the photo",
        "tell me what this picture shows", "produce alt text for this image"),
    "language/translation": (
        "translate this text to English", "translate the document into German",
        "what does this sentence mean in French", "convert this paragraph from Spanish to Turkish",
        "translate my message to Japanese", "give me the English version of this text",
        "render this letter in Italian", "how do you say this in Chinese"),
    "language/summarization": (
        "summarize this article", "give me a short summary of the report",
        "what are the key points of this document", "condense this text into a few sentences",
        "write a tl;dr for this post", "shorten this long email",
        "extract the main ideas from the paper", "brief overview of this meeting transcript"),
    "speech/speech_to_text": (
        "transcribe this audio", "convert this speech to text",
        "write down what is said in the recording", "turn the voice message into text",
        "generate subtitles from the audio track", "transcribe the meeting recording",
        "what words are spoken in this clip", "convert my voice note to text"),
}
TEST: dict[str, tuple[str, ...]] = {
    "vision/object_detection": (
        "where are the bicycles in this frame", "detect every person in the surveillance image",
        "find all the traffic signs in the picture", "locate the objects on the table in this photo",
        "mark the cars and trucks in this camera image"),
    "vision/image_captioning": (
        "describe the scene in this photo in one sentence", "write alt text for the picture",
        "what does this image depict", "create a caption for my holiday photo",
        "summarise what is shown in the picture"),
    "language/translation": (
        "translate this email into French", "I need this paragraph in English",
        "turn this Turkish text into German", "what is this phrase in Spanish",
        "translate the menu to English"),
    "language/summarization": (
        "summarise the news story in three sentences", "what is the gist of this report",
        "give me the main points of the article", "make a short version of this document",
        "tl;dr of this thread please"),
    "speech/speech_to_text": (
        "transcribe the voice memo", "turn this podcast audio into text",
        "write out what the speaker says in this recording", "make a transcript of the phone call",
        "convert the spoken lecture to text"),
}
OUT_OF_DOMAIN = ("book a table for two tonight", "what is the weather tomorrow",
                 "play some relaxing music", "order a large pizza", "set an alarm for 7 am")

Embedder = Callable[[Sequence[str]], np.ndarray]  # texts -> unit-length row vectors


def make_embedder(model: str | None, corpus: Sequence[str]) -> tuple[str, Embedder]:
    """(backend name, embedder): sentence-transformers if possible, else TF-IDF."""
    if model:
        try:
            from sentence_transformers import SentenceTransformer
            st = SentenceTransformer(model)
            return model, lambda texts: st.encode(list(texts), normalize_embeddings=True)
        except Exception as e:  # not installed, or the model cannot be downloaded
            log.warning("sentence-transformers model %r unavailable (%s); using TF-IDF", model, e)
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(corpus)
    return "tfidf", lambda texts: vec.transform(list(texts)).toarray()  # rows are L2-normalised


class IntentMatcher:
    """Nearest-centroid intent -> capability matcher."""

    def __init__(self, examples: dict[str, Sequence[str]], model: str | None = None,
                 threshold: float = 0.3) -> None:
        self.capabilities = list(examples)
        self.threshold = threshold
        corpus = [t for c in self.capabilities for t in examples[c]]
        self.backend, self.embed = make_embedder(model, corpus)
        centroids = np.array([self.embed(examples[c]).mean(axis=0) for c in self.capabilities])
        self.centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)

    def match(self, intent: str) -> tuple[str | None, float]:
        """(capability or None if below the threshold, cosine similarity of the best match)."""
        sims = self.centroids @ self.embed([intent])[0]
        best = int(np.argmax(sims))
        return (self.capabilities[best] if sims[best] >= self.threshold else None), float(sims[best])


@functools.lru_cache(maxsize=None)
def build_matcher(model: str | None, threshold: float) -> IntentMatcher:
    """One matcher per (model, threshold) and process; it is deterministic."""
    return IntentMatcher(TRAIN, model, threshold)


def evaluate(matcher: IntentMatcher) -> dict[str, Any]:
    """Held-out accuracy on TEST, rejection of OUT_OF_DOMAIN and the matching time."""
    pairs = [(c, t) for c, texts in TEST.items() for t in texts]
    start = time.perf_counter()
    predicted = [matcher.match(t)[0] for _, t in pairs]
    ms_per_query = (time.perf_counter() - start) * 1000 / len(pairs)
    return {
        "backend": matcher.backend,
        "threshold": matcher.threshold,
        "accuracy": float(np.mean([p == c for (c, _), p in zip(pairs, predicted)])),
        "no_match": float(np.mean([p is None for p in predicted])),
        "ood_rejected": float(np.mean([matcher.match(t)[0] is None for t in OUT_OF_DOMAIN])),
        "ms_per_query": ms_per_query,
        "confusion": [(c, p) for (c, _), p in zip(pairs, predicted)],  # (true, predicted)
    }


class CapQSemantic(CapQ):
    """``cap_q`` whose UEs send a free-text intent; the ingress router resolves it.

    Each request carries one TEST intent of its (true) capability, drawn from the
    ``semantic`` random stream. Resolution adds ``lookup_ms`` at the ingress
    router (recorded as the request's resolution delay, like the baseline's
    directory lookup). No match -> the request fails ("no_match"); a wrong
    match is routed to the wrong capability and fails at the reply
    ("wrong_capability").
    """

    name = "cap_q_semantic"

    def __init__(self, sim: Simulation) -> None:
        super().__init__(sim)
        s = sim.cfg["semantic"]
        self.matcher = build_matcher(s["model"], s["similarity_threshold"])
        self.lookup_ms = s["lookup_ms"]
        self.rng = sim.streams["semantic"]
        self._resolved: dict[str, str | None] = {}  # intent -> capability (matching is pure)

    def on_request(self, req: Request) -> None:
        intents = TEST[req.capability]
        self.sim.uplink(req, self._resolve, intents[int(self.rng.integers(len(intents)))])

    def _resolve(self, req: Request, intent: str) -> None:
        if intent not in self._resolved:
            self._resolved[intent] = self.matcher.match(intent)[0]
        self.sim.record(req).directory_ms += self.lookup_ms
        self.sim.engine.schedule(self.lookup_ms, self._resolved_at_ingress, req, intent)

    def _resolved_at_ingress(self, req: Request, intent: str) -> None:
        capability = self._resolved[intent]
        if capability is None:
            self.sim.close(req, False, "no_match")
        else:
            self.send(req, capability, intent)
