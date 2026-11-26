import pytest
from soma.memory_store import LongTermMemoryStore

def test_curiosity_quests_lifecycle(tmp_path):
    db_path = tmp_path / "memory.db"
    store = LongTermMemoryStore(db_path)

    # Empty topic validation
    with pytest.raises(ValueError):
        store.upsert_quest("", "What?", 0.5)

    # Upsert new quest
    id1 = store.upsert_quest("  Python Async  ", "How does asyncio work?", 0.4)
    assert id1 > 0

    # Upsert same normalized topic with lower uncertainty (should keep max uncertainty: 0.8 vs 0.4 -> wait, new is 0.2, old is 0.4, max is 0.4)
    id1_again = store.upsert_quest("python async", "Updated question?", 0.2)
    assert id1_again == id1

    # Upsert with higher uncertainty (0.9)
    store.upsert_quest("python async", "Final question?", 0.9)

    # Add second quest
    id2 = store.upsert_quest("Rust Lifetimes", "How do lifetimes work?", 0.7)

    # Check open quests sorting (highest uncertainty first)
    quests = store.open_quests(limit=10)
    assert len(quests) == 2
    assert quests[0]["topic"] == "python async"
    assert quests[0]["uncertainty"] == 0.9
    assert quests[0]["question"] == "Final question?"
    assert quests[1]["topic"] == "rust lifetimes"

    # Mark quest asked
    store.mark_quest_asked(id2)
    q2 = [q for q in store.open_quests() if q["id"] == id2][0]
    assert q2["status"] == "asked"
    assert q2["asked_count"] == 1

    # Resolve quest
    store.resolve_quest(id1, "Asyncio is built on event loops.")
    stats = store.quest_stats()
    assert stats == {"open": 1, "resolved": 1}

    # Resolved quest should not appear in open_quests
    open_q = store.open_quests()
    assert len(open_q) == 1
    assert open_q[0]["id"] == id2

    # Upserting a resolved quest should not modify it
    store.upsert_quest("python async", "Should not change", 1.0)
    resolved_check = store._connect().execute("SELECT question, uncertainty FROM curiosity_quests WHERE id = ?", (id1,)).fetchone()
    assert resolved_check["question"] == "Final question?"
    assert resolved_check["uncertainty"] == 0.9

    # Clear table
    store.clear()
    assert store.quest_stats() == {"open": 0, "resolved": 0}
