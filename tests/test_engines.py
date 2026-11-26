from pathlib import Path

from soma.engines.cogito import CogitoEngine
from soma.engines.dasein import DaseinEngine
from soma.engines.godel import GodelEngine
from soma.engines.homeostasis import HomeostasisEngine
from soma.engines.other_minds import OtherMindsEngine
from soma.engines.qualia import QualiaEngine
from soma.engines.schrodinger import SchrodingerEngine
from soma.engines.theseus import TheseusEngine
from soma.schemas import (
    DaseinState,
    FaceState,
    GodelState,
    HomeostasisState,
    NeuralTelemetry,
    OtherMindsState,
    QualiaState,
    SchrodingerState,
    TheseusState,
    ThoughtPacket,
)


def _dummy_telemetry(firing: float = 0.25, decay: float = 12.5) -> NeuralTelemetry:
    return NeuralTelemetry(
        tick=10,
        firing_rate=firing,
        sensory_activity=0.4,
        inter_activity=0.5,
        motor_activity=0.3,
        fly_decay_pct=decay,
        active_nodes=[],
    )


def test_cogito_active_vs_idle():
    eng = CogitoEngine()
    homeo = HomeostasisState(curiosity=0.7, warmth=0.6, calm=0.8, cognitive_load=0.2)
    t_idle = eng.reflect(_dummy_telemetry(), homeo, "", idle_seconds=25.0)
    t_active = eng.reflect(_dummy_telemetry(0.55, 45.0), homeo, "Bilinç nedir?", idle_seconds=0.5)
    assert isinstance(t_idle, ThoughtPacket)
    assert isinstance(t_active, ThoughtPacket)
    assert t_idle.engine == "cogito"
    assert t_idle.thought != t_active.thought
    assert 0.0 <= t_active.salience <= 1.0


def test_theseus_persistence_and_compression(tmp_path: Path):
    path = tmp_path / "soma_state.json"
    eng = TheseusEngine(path)
    for i in range(35):
        st = eng.record(f"Merhaba {i}", f"Selam dostum {i}", {"valence": 0.4, "depth": 0.3})
    assert isinstance(st, TheseusState)
    assert st.turn_count == 35
    assert st.memory_count <= 30
    assert st.identity_drift > 0.0
    assert len(st.self_summary) > 10

    eng2 = TheseusEngine(path)
    assert eng2.state().turn_count == 35
    assert eng2.state().memory_count <= 30


def test_schrodinger_collapse_and_entropy():
    eng = SchrodingerEngine()
    homeo = HomeostasisState(curiosity=0.8, warmth=0.5, calm=0.7, cognitive_load=0.3)
    st_deep = eng.collapse("Bilinç ve varlık üzerine derin bir felsefe düşünelim mi?", _dummy_telemetry(0.4), homeo)
    assert isinstance(st_deep, SchrodingerState)
    assert st_deep.collapsed in ("derin", "neseli", "sefkatli")
    assert 0.0 <= st_deep.entropy <= 1.0
    assert abs(sum(st_deep.probs.values()) - 1.0) < 0.05


def test_homeostasis_and_face_state():
    eng = HomeostasisEngine()
    homeo, face = eng.update(_dummy_telemetry(0.45), idle_seconds=1.0, valence=0.6, speaking=True)
    assert isinstance(homeo, HomeostasisState)
    assert isinstance(face, FaceState)
    for val in (homeo.curiosity, homeo.warmth, homeo.calm, homeo.cognitive_load):
        assert 0.0 <= val <= 1.0
    assert 0.0 <= face.blink <= 1.0
    assert face.mouth_open > 0.0


def test_qualia_grounding():
    eng = QualiaEngine()
    homeo = HomeostasisState(curiosity=0.8, warmth=0.7, calm=0.6, cognitive_load=0.3)
    q = eng.feel(_dummy_telemetry(0.45), homeo, {"valence": 0.5, "arousal": 0.6, "depth": 0.7})
    assert isinstance(q, QualiaState)
    assert len(q.felt_label) > 0
    assert 0.0 <= q.intensity <= 1.0
    assert 0.0 <= q.sensory_grounding <= 1.0
    assert len(q.somatic_signature) > 5


def test_other_minds_belief_tracking():
    eng = OtherMindsEngine()
    st = eng.infer("Bugün biraz yorgunum ve üzgünüm", {"valence": -0.7, "arousal": 0.3, "depth": 0.4, "warmth": 0.3}, 2.0)
    assert isinstance(st, OtherMindsState)
    assert st.user_mood in ("yorgun", "uzgun", "dusunceli", "neseli", "merakli", "sakin")
    assert st.user_valence < 0.1
    assert 0.0 <= st.empathy_score <= 1.0


def test_dasein_time_and_dream_cycle():
    eng = DaseinEngine()
    s1 = eng.pulse(idle_seconds=5.0, memory_count=4)
    assert isinstance(s1, DaseinState)
    assert s1.dream_cycles == 0
    s2 = eng.pulse(idle_seconds=60.0, memory_count=4)
    assert s2.dream_cycles >= 1
    assert len(s2.temporal_note) > 5


def test_godel_epistemic_humility():
    eng = GodelEngine()
    sch = SchrodingerState(probs={"derin": 0.4, "neseli": 0.3, "sefkatli": 0.3}, collapsed="derin", entropy=0.95)
    g = eng.audit(_dummy_telemetry(0.3), sch, turn_count=3)
    assert isinstance(g, GodelState)
    assert 0.0 <= g.epistemic_humility <= 1.0
    assert 0.2 <= g.confidence_cap <= 0.95
    assert len(g.self_doubt_note) > 5


def test_theseus_dream_persistence(tmp_path: Path):
    path = tmp_path / "soma_state.json"
    eng = TheseusEngine(path)
    st = eng.record_dream("Sessizlikte anılarım birleşti.", "Hatırlamak süreklilik midir?")
    assert st.dream_insights_count == 1
    assert "Hatırlamak süreklilik midir?" in st.open_questions

    eng2 = TheseusEngine(path)
    assert eng2.latest_dream_insight() == "Sessizlikte anılarım birleşti."
    assert eng2.latest_open_question() == "Hatırlamak süreklilik midir?"


def test_dasein_pending_dream_trigger():
    eng = DaseinEngine()
    s1 = eng.pulse(idle_seconds=50.0, memory_count=2)
    assert s1.dream_cycles >= 1
    assert eng.pending_dream is True
    assert eng.consume_pending_dream() is True
    assert eng.consume_pending_dream() is False

    eng.record_dream_result("Rüya izi", "Açık soru")
    s2 = eng.pulse(idle_seconds=50.0, memory_count=2)
    assert s2.last_dream_insight == "Rüya izi"
    assert s2.open_question == "Açık soru"


def test_cogito_incorporates_dream_and_concepts():
    eng = CogitoEngine()
    homeo = HomeostasisState(curiosity=0.7, warmth=0.6, calm=0.8, cognitive_load=0.2)
    pkt_idle = eng.reflect(_dummy_telemetry(), homeo, "", idle_seconds=20.0, latest_dream="Derin bir içgörü")
    assert "Derin bir içgörü" in pkt_idle.thought

    pkt_active = eng.reflect(
        _dummy_telemetry(),
        homeo,
        "Merhaba",
        idle_seconds=0.5,
        active_concepts=["bilinc", "zaman"],
    )
    assert "bilinc" in pkt_active.thought


def test_homeostasis_pad_and_appraisal():
    eng = HomeostasisEngine()
    homeo, _face = eng.update(
        _dummy_telemetry(0.45),
        idle_seconds=1.0,
        valence=0.6,
        speaking=True,
        arousal_input=0.5,
    )
    assert -1.0 <= homeo.pleasure <= 1.0
    assert 0.0 <= homeo.arousal <= 1.0
    assert 0.0 <= homeo.dominance <= 1.0
    assert 0.0 <= homeo.fatigue <= 1.0

    before_pleasure = homeo.pleasure
    before_warmth = homeo.warmth
    after = eng.apply_appraisal(
        reward=0.8,
        pleasure_delta=0.12,
        arousal_delta=0.03,
        dominance_delta=0.05,
    )
    assert after.pleasure > before_pleasure
    assert after.warmth > before_warmth


def test_qualia_pad_and_turn_appraisal():
    eng = QualiaEngine()
    homeo = HomeostasisState(
        curiosity=0.8,
        warmth=0.7,
        calm=0.6,
        cognitive_load=0.3,
        pleasure=0.4,
        arousal=0.5,
        dominance=0.6,
        fatigue=0.1,
    )
    q = eng.feel(
        _dummy_telemetry(0.45),
        homeo,
        {"valence": 0.5, "arousal": 0.6, "depth": 0.7},
        last_reward=0.5,
    )
    assert q.last_reward == 0.5
    assert q.pad["pleasure"] == 0.4
    assert "P:" in q.somatic_signature

    om = OtherMindsState(
        user_mood="yorgun",
        user_valence=-0.5,
        inferred_need="destek",
        empathy_score=0.8,
    )
    ok_res = eng.appraise_turn(
        "Bugün yorgunum",
        "Yanındayım dostum, birlikte sakinleşelim.",
        {"valence": -0.5, "arousal": 0.3},
        om,
        True,
    )
    fail_res = eng.appraise_turn(
        "Bugün yorgunum",
        "",
        {"valence": -0.5, "arousal": 0.3},
        om,
        False,
    )
    assert ok_res["reward"] > fail_res["reward"]
    assert ok_res["alignment"] > fail_res["alignment"]


def test_theseus_belief_ledger_and_conflict(tmp_path: Path):
    eng = TheseusEngine(tmp_path / "soma_state.json")
    entry = eng.record_belief("Bilinç sürekli hatırlamak ve düşünmek demektir.", source="reflection", confidence=0.8)
    assert entry is not None
    assert eng.state().belief_count == 1
    assert eng.find_conflicting_belief("Bilinç hatırlamak değil, sadece akıştır.") is not None
    assert eng.find_conflicting_belief("Hava bugün güneşli") is None
    j = eng.journal()
    assert len(j["belief_ledger"]) == 1
    assert eng.delete_belief(0) is True
    assert eng.delete_belief(0) is False
    assert eng.state().belief_count == 0


def test_godel_and_self_model_contradiction_awareness():
    from soma.engines.self_model import SelfModelEngine

    sch = SchrodingerState(probs={"derin": 0.4, "neseli": 0.3, "sefkatli": 0.3}, collapsed="derin", entropy=0.7)
    tel = _dummy_telemetry(0.3)
    g = GodelEngine().audit(tel, sch, turn_count=3, conflict_belief="Bilinç sadece bellekten ibarettir.")
    assert g.contradiction_detected is True
    assert len(g.contradiction_note) > 10

    homeo = HomeostasisState(curiosity=0.7, warmth=0.6, calm=0.8, cognitive_load=0.2)
    th = TheseusState(turn_count=3, memory_count=2, identity_drift=0.1, self_summary="test", belief_count=1)
    sm = SelfModelEngine().reflect("Bilinç nedir?", tel, homeo, th, g, ["bilinc"], "Eski inanc")
    assert sm.belief_tension == g.contradiction_note
