from __future__ import annotations

from pydantic import BaseModel, Field


class BrainConfig(BaseModel):
    max_neurons: int = 2000
    dt: float = 0.05
    leak: float = 0.85
    threshold: float = 1.0
    stdp_rate: float = 0.015


class ActiveNode(BaseModel):
    id: int
    x: float
    y: float
    role: str
    v: float
    fired: bool


class NeuralTelemetry(BaseModel):
    tick: int
    firing_rate: float
    sensory_activity: float
    inter_activity: float
    motor_activity: float
    fly_decay_pct: float
    active_nodes: list[ActiveNode] = Field(default_factory=list)
    cortex_activity: dict[str, float] = Field(default_factory=dict)
    neurotransmitters: dict[str, float] = Field(default_factory=dict)


class ThoughtPacket(BaseModel):
    engine: str
    thought: str
    salience: float
    timestamp: float


class SchrodingerState(BaseModel):
    probs: dict[str, float]
    collapsed: str
    entropy: float


class TheseusState(BaseModel):
    turn_count: int
    memory_count: int
    identity_drift: float
    self_summary: str
    dream_insights_count: int = 0
    open_questions: list[str] = Field(default_factory=list)
    belief_count: int = 0


class HomeostasisState(BaseModel):
    curiosity: float
    warmth: float
    calm: float
    cognitive_load: float
    pleasure: float = 0.2
    arousal: float = 0.25
    dominance: float = 0.5
    fatigue: float = 0.1


class FaceState(BaseModel):
    blink: float
    pupil: float
    brow: float
    smile: float
    glow_hue: float
    energy: float
    mouth_open: float


class QualiaState(BaseModel):
    felt_label: str
    intensity: float
    sensory_grounding: float
    somatic_signature: str
    pad: dict[str, float] = Field(default_factory=dict)
    last_reward: float = 0.0


class OtherMindsState(BaseModel):
    user_mood: str
    user_valence: float
    inferred_need: str
    empathy_score: float


class DaseinState(BaseModel):
    idle_seconds: float
    session_age_seconds: float
    dream_cycles: int
    temporal_note: str
    last_dream_insight: str = ""
    open_question: str = ""


class GodelState(BaseModel):
    epistemic_humility: float
    self_doubt_note: str
    confidence_cap: float
    contradiction_detected: bool = False
    contradiction_note: str = ""


class SelfModelState(BaseModel):
    clock_str: str
    time_of_day: str
    existential_mode: bool
    thesis: str
    antithesis: str
    synthesis_direction: str
    active_concepts: list[str] = Field(default_factory=list)
    self_belief: str = ""
    belief_tension: str = ""


class PhilosophyState(BaseModel):
    cogito: ThoughtPacket
    theseus: TheseusState
    schrodinger: SchrodingerState
    homeostasis: HomeostasisState
    qualia: QualiaState
    other_minds: OtherMindsState
    dasein: DaseinState
    godel: GodelState
    self_model: SelfModelState | None = None
