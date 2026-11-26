"""Model-agnostic Cognitive Core for SOMA MIND (GWT + AST + Active Inference + CoALA Moment Compiler)."""
from soma.cognition.active_inference import ActiveInferenceEngine
from soma.cognition.attention_schema import AttentionSchema
from soma.cognition.curiosity_queue import CuriosityQueue
from soma.cognition.global_workspace import GlobalWorkspace, WorkspaceSignal
from soma.cognition.moment_compiler import CognitiveCore

__all__ = [
    "ActiveInferenceEngine",
    "AttentionSchema",
    "CognitiveCore",
    "CuriosityQueue",
    "GlobalWorkspace",
    "WorkspaceSignal",
]
