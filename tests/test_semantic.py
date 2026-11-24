"""Semantic front-end: intent matching and the cap_q_semantic method."""

from capnet import semantic
from capnet.semantic import OUT_OF_DOMAIN, TRAIN, IntentMatcher, evaluate
from capnet.simulation import Simulation, load_config


def test_tfidf_matcher_on_held_out_intents():
    m = IntentMatcher(TRAIN, model=None, threshold=0.3)
    r = evaluate(m)
    assert r["backend"] == "tfidf"
    assert r["accuracy"] >= 0.9 and r["ood_rejected"] == 1.0
    assert m.match("detect objects in this photo")[0] == "vision/object_detection"
    assert all(m.match(t)[0] is None for t in OUT_OF_DOMAIN)


def short_cfg():
    cfg = load_config("configs/normal.yaml")
    cfg["sim"].update(sim_time_ms=6000, warmup_ms=1000)
    cfg["semantic"]["model"] = None  # TF-IDF, no model download in tests
    return cfg


def test_cap_q_semantic_adds_lookup_and_fails_wrong_matches():
    cfg = short_cfg()
    m = Simulation(cfg, "cap_q_semantic").run()
    recs = m.records
    assert all(r.closed for r in recs)
    assert all(r.directory_ms == cfg["semantic"]["lookup_ms"] for r in recs)
    wrong = [r for r in recs if r.reason == "wrong_capability"]
    assert wrong and {r.capability for r in wrong} == {"speech/speech_to_text"}


def test_cap_q_semantic_with_perfect_intents(monkeypatch):
    """Intents taken from the training set always match: no wrong-capability failures."""
    monkeypatch.setattr(semantic, "TEST", TRAIN)
    m = Simulation(short_cfg(), "cap_q_semantic").run()
    assert not any(r.reason in ("wrong_capability", "no_match") for r in m.records)
