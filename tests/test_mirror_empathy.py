from soma.engines.other_minds import OtherMindsEngine
from soma.sensory_bridge import SensoryBridge


def test_sensory_bridge_privacy_off_blocks_prosody():
    bridge = SensoryBridge()
    st = bridge.ingest(
        {"mic_energy": 0.8, "speech_rate": 0.9, "pause_ratio": 0.75, "voice_pitch": -0.6},
        privacy_mode="off",
    )
    assert st["pause_ratio"] == 0.0
    assert st["voice_pitch"] == 0.0
    assert st["freshness"] == 0.0

    st_on = bridge.ingest({"pause_ratio": 1.5, "voice_pitch": -2.0}, privacy_mode="audio_only")
    assert st_on["pause_ratio"] == 1.0
    assert st_on["voice_pitch"] == -1.0
    assert st_on["freshness"] > 0.05


def test_infer_from_prosody_stale_keeps_state():
    eng = OtherMindsEngine()
    before_val = eng.user_valence
    before_mood = eng.user_mood
    res = eng.infer_from_prosody({"freshness": 0.05, "pause_ratio": 0.9, "voice_pitch": -0.9})
    assert eng.user_valence == before_val
    assert eng.user_mood == before_mood
    assert res["mood"] == before_mood


def test_infer_from_prosody_moods():
    eng_tired = OtherMindsEngine()
    res_tired = eng_tired.infer_from_prosody(
        {"freshness": 1.0, "voice_pitch": -0.5, "mic_energy": 0.1, "pause_ratio": 0.7, "speech_rate": 0.2}
    )
    assert res_tired["mood"] == "yorgun"
    assert res_tired["glow_tint"] == "#a78bfa"

    eng_happy = OtherMindsEngine()
    eng_happy.user_valence = 0.35
    res_happy = eng_happy.infer_from_prosody(
        {"freshness": 1.0, "voice_pitch": 0.8, "mic_energy": 0.8, "pause_ratio": 0.0, "speech_rate": 0.5}
    )
    assert res_happy["mood"] == "neseli"
    assert res_happy["glow_tint"] == "#f59e0b"

    eng_curious = OtherMindsEngine()
    res_curious = eng_curious.infer_from_prosody(
        {"freshness": 1.0, "voice_pitch": 0.1, "mic_energy": 0.4, "pause_ratio": 0.1, "speech_rate": 0.7}
    )
    assert res_curious["mood"] == "merakli"
    assert res_curious["glow_tint"] == "#38bdf8"


def test_mirror_expression_bounds():
    eng = OtherMindsEngine()
    for mood, val, emp in (
        ("yorgun", -5.0, 2.0),
        ("neseli", 5.0, 2.0),
        ("merakli", 0.5, -1.0),
        ("sakin", 0.0, 0.5),
    ):
        eng.user_mood = mood
        eng.user_valence = val
        eng.empathy_score = emp
        out = eng.mirror_expression()
        assert -0.2 <= out["smile"] <= 0.45
        assert -0.2 <= out["brow_lift"] <= 0.35
        assert -0.18 <= out["head_tilt"] <= 0.18
        assert out["glow_tint"] in ("#38bdf8", "#f59e0b", "#a78bfa", "#10b981")
        assert 0.0 <= out["intensity"] <= 0.45
