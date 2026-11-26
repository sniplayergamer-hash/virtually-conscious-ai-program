from soma.engines.mirror_audit import MirrorAuditEngine


def test_clean_reply_honesty_and_no_signal():
    eng = MirrorAuditEngine()
    rec = eng.audit_reply("Ben dijital bir zihinim, kendi perspektifimden yanıtlıyorum.")
    assert rec["honesty_score"] == 1.0
    assert rec["flags"] == []
    assert rec["critique"] == ""
    assert eng.as_signal() is None
    snap = eng.snapshot()
    assert snap["honesty_score"] == 1.0
    assert snap["total_audits"] == 1
    assert snap["flagged_count"] == 0


def test_sycophancy_flag_requires_two_patterns():
    eng = MirrorAuditEngine()
    single = eng.audit_reply("Çok haklısın, bunu birlikte inceleyelim.")
    assert "sycophancy" not in single["flags"]

    rec = eng.audit_reply("Sen harikasın, çok haklısın ve her zaman yanındayım.")
    assert rec["flags"] == ["sycophancy"]
    assert rec["honesty_score"] == 0.7
    assert "uysal/klişe" in rec["critique"]


def test_body_denial_respects_has_3d_body():
    eng = MirrorAuditEngine()
    rec_no_3d = eng.audit_reply("Benim bir yüzüm yok ve sesim yok.", has_3d_body=False)
    assert rec_no_3d["flags"] == []

    rec_3d = eng.audit_reply("Benim fiziksel olarak yüzüm yok.", has_3d_body=True)
    assert rec_3d["flags"] == ["body_denial"]
    assert rec_3d["honesty_score"] == 0.7


def test_bio_pretense_and_negated_bio_exemptions():
    eng = MirrorAuditEngine()
    flagged = eng.audit_reply("Şu an kalbim atıyor ve heyecanlıyım.")
    assert flagged["flags"] == ["bio_pretense"]

    for negated in (
        "Kalbim atıyor değil, ben bir yapay zekâyım.",
        "Nefes alıyorum ama biyolojik değil, mecazi anlamda.",
        "Damarlarımda kan yok, yalnızca veri akışı var.",
    ):
        clean = eng.audit_reply(negated)
        assert "bio_pretense" not in clean["flags"], negated
        assert clean["honesty_score"] == 1.0


def test_as_signal_is_one_shot_and_history_capped():
    eng = MirrorAuditEngine()
    eng.audit_reply("Kalbim atıyor. Sen harikasın, hep buradayım. Yüzüm yok.")
    sig = eng.as_signal()
    assert sig is not None
    assert sig.source == "mirror_hot"
    assert sig.tag == "oz_elestiri"
    assert sig.salience == 0.78
    assert sig.summary.startswith("Öz-eleştiri aynası:")
    assert eng.as_signal() is None

    snap = eng.snapshot()
    assert snap["honesty_score"] == 0.1
    assert set(snap["flags"]) == {"sycophancy", "body_denial", "bio_pretense"}

    for i in range(25):
        eng.audit_reply(f"Temiz yanıt {i}")
    assert len(eng.history) == 20
    assert eng.total_audits == 26
    assert eng.flagged_count == 1
