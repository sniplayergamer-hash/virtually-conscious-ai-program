# SOMA MIND v3 — Modelden Bağımsız Bilişsel Mimari Şeması

Bu belge, **SOMA MIND** projesinin kalıcı mimari omurgasını, katman sınırlarını ve gelecek geliştirmelerde bozulmaması gereken sözleşmeleri tanımlar. Amaç: hangi LLM seçilirse seçilsin (Ollama, OpenRouter, Gemini veya özel CLI), kimliği, hafızası, sinir ağı ve öz-izleme döngüsü dışarıda yaşayan sağlam bir **2. Beyin / Bilişsel Ayna** iskeleti üzerinde ilerlemektir.

---

## 1. Katmanlı Mimari Şema

```text
[Kullanıcı / Masaüstü / Mikrofon / Kamera]
                    │
                    ▼
   ┌─────────────────────────────────────┐
   │ 1. DUYUSAL & BAĞLAM KATMANI         │
   │    soma/sensory_bridge.py           │
   │    (TTL sönümleme + gizlilik modu)  │
   └──────────────────┬──────────────────┘
                      ▼
   ┌─────────────────────────────────────┐
   │ 2. NÖRAL & PLASTİSİTE ÇEKİRDEĞİ     │
   │    soma/brain.py (166.700 LIF nöron)│
   │    - 6 Korteks + 5 Nörotransmitter  │
   │    - Çift yönlü engram çağrışımı    │
   │    - Vektörel 3-faktörlü STDP       │
   └──────────────────┬──────────────────┘
                      ▼
   ┌─────────────────────────────────────┐
   │ 3. BELLEK & FELSEFE MOTORLARI       │
   │    soma/memory_store.py (SQLite+BM25│
   │    soma/engines/* (Theseus, Cogito, │
   │    Homeostasis, Qualia, Gödel, vb.) │
   └──────────────────┬──────────────────┘
                      ▼
   ┌─────────────────────────────────────┐
   │ 4. BİLİŞSEL ÇEKİRDEK (Sıfır-Token)  │
   │    soma/cognition/                  │
   │    ├─ AttentionSchema (AST)         │
   │    │   └─ Tur öncesi tahmin /       │
   │    │      Tur sonrası hata ölçümü   │
   │    ├─ GlobalWorkspace (GWT)         │
   │    │   └─ Yarışmacı önem kapısı     │
   │    │      (yalnızca en güçlü 3 iz)  │
   │    ├─ ActiveInference (FEP)         │
   │    │   └─ Epistemik belirsizlik &   │
   │    │      içsel merak politikası    │
   │    └─ ConsciousMomentCompiler       │
   │        └─ Modelden bağımsız kısa    │
   │           Türkçe "Bilinç Anı"       │
   └──────────────────┬──────────────────┘
                      ▼
   ┌─────────────────────────────────────┐
   │ 5. DİL KORTEKSİ (Değiştirilebilir)  │
   │    soma/backends/*                  │
   │    (Ollama / OpenRouter / Gemini)   │
   │    *Yalnızca ses telleri; kimlik    │
   │     ve hafıza burada yaşamaz.*      │
   └──────────────────┬──────────────────┘
                      ▼
   ┌─────────────────────────────────────┐
   │ 6. BEDEN & ARAYÜZ KATMANI           │
   │    soma/server.py + static/index.html│
   │    (3B WebGL kafa, dudak senkronu,  │
   │     düşünme/dinleme mikro ifadeleri)│
   └─────────────────────────────────────┘
```

---

## 2. Çekirdek Modül Sözleşmeleri (Bozulmaması Gereken Kurallar)

1. **Biliş ≠ Dil Ayrımı (`soma/cognition/moment_compiler.py`):**
   - Bilişsel durum (GWT + AST + Active Inference + FlyWire + SQLite) tamamen yerel ve **0-token** çalışır.
   - Seçilen LLM'e ham İngilizce alan adları, kod terimleri veya tüm 10 motorun uzun dökümü verilmez; yalnızca `CognitiveCore.broadcast_and_compile()` çıktısı olan kısa Türkçe **Bilinç Anı** aktarılır.
2. **Küresel Çalışma Alanı Kapısı (`soma/cognition/global_workspace.py`):**
   - Her turda tüm içsel adaylar (`celiski`, `zaman`, `cagrisim`, `ani`, `ruya`, `soru`, `ortam`, `enerji`, `yorgunluk`) `0.0–1.0` önem skoruyla yarışır ve en fazla `max_winners=3` sinyal sahneye çıkar.
3. **Dikkat Şeması Döngüsü (`soma/cognition/attention_schema.py`):**
   - `pre_turn`: Mesaj gelir gelmez beklenen korteks ve duygusal yönü tahmin eder.
   - `post_turn`: Gerçekleşen korteks aktivitesi ve değerlikle farkı (`prediction_error`) ve öz-tutarlılığı (`self_coherence`) günceller.
4. **Aktif Çıkarım Politikası (`soma/cognition/active_inference.py`):**
   - Sabit zamanlayıcı yerine `epistemic_uncertainty`, `pragmatic_drive` ve `free_energy` hesabıyla `steady_presence`, `deepen_dialogue`, `reflect_and_dream` veya `proactive_inquire` politikası seçer.
5. **Kalıcı Bellek Garantisi (`soma/memory_store.py` & `soma/engines/theseus.py`):**
   - JSON penceresi hızlı erişim için son 30 turu tutar; tüm turlar ve rüya düğümleri (`dream_nodes`) SQLite + FTS5 BM25 veritabanında (`data/soma_state.db`) kayıpsız saklanır.

---

## 3. API Yüzeyi

* `GET /api/state` — Nöral telemetri, 3B yüz durumu, felsefe motorları, `associations`, `sensory_bridge` ve `cognition` anlık özeti.
* `GET /api/cognition` — GWT kazananları, AST öz-tahmin hatası/tutarlılığı, Active Inference serbest enerji/politika durumu ve derlenen `moment_summary`.
* `GET /api/memory/search?q=...&limit=5` — SQLite BM25 + Türkçe kök hibrit uzun süreli bellek araması.
* `POST /api/sensory` & WebSocket `{"type": "sensory", ...}` — Gizlilik moduna (`off` / `audio_only` / `full`) tabi canlı ses, varlık ve masaüstü odak girişi.

---

## 4. Gelecek Geliştirme Kuralları (Regresyon Koruması)

* Yeni bir bilişsel yetenek eklenirken doğrudan `soma/mind.py` prompt'unu şişirmek yerine `CognitiveCore` içine yeni bir `WorkspaceSignal` adayı olarak bağlayın; böylece GWT yarışması prompt uzunluğunu her zaman dengede tutar.
* Her değişiklikten sonra `pytest -q tests/` çalıştırarak çekirdek sözleşmelerin (bellek, engram, duyusal köprü ve bilişsel çekirdek) tamamının yeşil kaldığını doğrulayın.
