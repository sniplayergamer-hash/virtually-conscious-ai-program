"""Lightweight Turkish/English affect and philosophical signal extractor (0 external deps)."""
from __future__ import annotations

import math
import re

_POSITIVE_WORDS = {
    "merhaba", "selam", "harika", "güzel", "guzel", "sevgi", "seviyorum", "dost",
    "arkadaş", "arkadas", "mutlu", "huzur", "teşekkür", "tesekkur", "iyi", "keyif",
    "gül", "gul", "kahkaha", "şaka", "saka", "oyun", "süper", "super", "canım",
    "umut", "sevin", "hoş", "hos", "tatlı", "tatli", "harik", "muhteşem", "muhtesem",
    "hello", "hi", "love", "happy", "friend", "great", "good", "thanks", "haha",
}
_POSITIVE_STEMS = (
    "mutlu", "sevin", "güzel", "guzel", "harik", "huzur", "teşekkür", "tesekkur",
    "keyif", "umutl", "seviy", "sevdi", "hoşla", "hosla", "gülüm", "gulum", "ferah",
    "iyiyd", "iyiyi", "mükem", "mukem",
)
_NEGATIVE_WORDS = {
    "üzgün", "uzgun", "kötü", "kotu", "yalnız", "yalniz", "korku", "kaygı", "kaygi",
    "sinir", "yorgun", "acı", "aci", "ağla", "agla", "boş", "bos", "karanlık",
    "karanlik", "bunalım", "bunalim", "kızgın", "kizgin", "öfke", "ofke", "sıkıl",
    "sad", "tired", "lonely", "hurt", "angry", "bad", "fear", "anxious", "empty",
}
_NEGATIVE_STEMS = (
    "üzgün", "uzgun", "üzüld", "uzuld", "üzül", "uzul", "korku", "korkt", "kaygı",
    "kaygi", "yalnız", "yalniz", "yorgun", "sinir", "kızgın", "kizgin", "öfkel",
    "ofkel", "sıkıl", "sikil", "bunal", "ağlıy", "agliy", "boğul", "bogul", "kötü",
    "kotu", "acıyo", "aciyo", "çares", "cares", "endiş", "endis",
)
_NEGATION_WORDS = {"değil", "degil", "yok", "hiç", "hic", "olmaz", "hayır", "hayir", "not", "never", "no"}
_DEPTH_WORDS = {
    "bilinç", "bilinc", "felsefe", "varlık", "varlik", "zaman", "evren", "ruh",
    "cogito", "theseus", "schrödinger", "schrodinger", "kuantum", "kimlik", "anlam",
    "yaşam", "yasam", "ölüm", "olum", "düşün", "dusun", "gerçek", "gercek", "rüya",
    "ruya", "farkında", "farkinda", "irade", "benlik", "uyanış", "uyanis", "his",
    "consciousness", "meaning", "existence", "identity", "paradox", "why", "neden",
}
_DEPTH_STEMS = (
    "bilinç", "bilinc", "felsef", "varlık", "varlik", "kimlik", "anlam", "düşün",
    "dusun", "gerçek", "gercek", "farkınd", "farkind", "benlik", "irade", "uyanış",
    "uyanis", "hisset", "hissed", "hafıza", "hafiza", "bellek", "sürekl", "surekl",
    "özgür", "ozgur", "varolu", "varol", "kişili", "kisili", "merakl",
)
_PLAYFUL_WORDS = {
    "haha", "hahaha", "şaka", "saka", "komik", "oyun", "eğlen", "eglen", "sinek",
    "vız", "viz", "kedi", "kahve", "espri", "lol", "xd", ":)", "😄", "😂",
}
_WARM_WORDS = {
    "dost", "arkadaş", "arkadas", "birlikte", "yanında", "yaninda", "dinle", "hisset",
    "can", "merak", "teşekkür", "tesekkur", "seninle", "biz", "sevgi", "friend", "care",
    "samimi", "içten", "icten", "güven", "guven", "kalp",
}
_WARM_STEMS = (
    "arkada", "dost", "birlik", "seninl", "teşekk", "tesekk", "merakl", "samim",
    "içten", "icten", "güven", "guven", "yanınd", "yanind", "dinliy", "hissed",
)


def _has_match(tok: str, exact: set[str], stems: tuple[str, ...] = ()) -> bool:
    if tok in exact:
        return True
    if stems and len(tok) >= 4:
        return any(tok.startswith(s) for s in stems)
    return False


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+", text.lower())


def extract_affect(text: str) -> dict[str, float]:
    """Compute compact affect and cognitive signals in <1 ms with Turkish stem & negation awareness."""
    tokens = tokenize(text)
    if not tokens:
        return {
            "valence": 0.0,
            "arousal": 0.1,
            "novelty": 0.1,
            "warmth": 0.2,
            "playfulness": 0.1,
            "depth": 0.1,
        }

    pos = 0.0
    neg = 0.0
    for idx, t in enumerate(tokens):
        next_neg = idx + 1 < len(tokens) and tokens[idx + 1] in _NEGATION_WORDS
        prev_neg = idx > 0 and tokens[idx - 1] in _NEGATION_WORDS
        flipped = next_neg or prev_neg
        if _has_match(t, _POSITIVE_WORDS, _POSITIVE_STEMS):
            if flipped:
                neg += 0.8
            else:
                pos += 1.0
        elif _has_match(t, _NEGATIVE_WORDS, _NEGATIVE_STEMS):
            if flipped:
                pos += 0.5
            else:
                neg += 1.0

    dep = sum(1 for t in tokens if _has_match(t, _DEPTH_WORDS, _DEPTH_STEMS))
    ply = sum(1 for t in tokens if t in _PLAYFUL_WORDS)
    wrm = sum(1 for t in tokens if _has_match(t, _WARM_WORDS, _WARM_STEMS))

    exclam = text.count("!") + text.count("?") * 0.5
    unique_ratio = len(set(tokens)) / max(1, len(tokens))
    length_factor = min(1.0, len(tokens) / 18.0)

    valence = max(-1.0, min(1.0, (pos - neg) / max(1.0, len(tokens) * 0.35)))
    arousal = max(0.05, min(1.0, 0.2 + 0.25 * length_factor + 0.15 * exclam + 0.15 * (pos + neg)))
    novelty = max(0.1, min(1.0, 0.35 * unique_ratio + 0.35 * length_factor + 0.15 * (dep > 0)))
    warmth = max(0.05, min(1.0, 0.25 + 0.25 * wrm + max(0.0, valence) * 0.3))
    playfulness = max(0.05, min(1.0, 0.15 + 0.35 * ply + (0.15 if "!" in text else 0.0)))
    depth = max(0.05, min(1.0, 0.15 + 0.35 * dep + (0.2 if "?" in text else 0.0)))

    return {
        "valence": round(valence, 4),
        "arousal": round(arousal, 4),
        "novelty": round(novelty, 4),
        "warmth": round(warmth, 4),
        "playfulness": round(playfulness, 4),
        "depth": round(depth, 4),
    }


def shannon_entropy(probs: dict[str, float]) -> float:
    """Normalized Shannon entropy in [0, 1] over discrete stance probabilities."""
    vals = [max(0.0, p) for p in probs.values()]
    total = sum(vals)
    if total <= 0.0 or len(vals) <= 1:
        return 0.0
    ent = 0.0
    for v in vals:
        p = v / total
        if p > 1e-9:
            ent -= p * math.log2(p)
    return round(ent / math.log2(len(vals)), 4)
