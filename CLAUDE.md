# Capability-Aware Agent Routing — Proje Rehberi

> Bu dosya, bu repoda çalışan Claude Code (ve takım üyeleri) için ana bağlam dosyasıdır.
> Önce **projeyi** anlatır (Bölüm 1–3), sonra **simülasyon kodunun** nasıl yazılacağını tanımlar (Bölüm 4–12).
> Kod yazmadan önce bu dosyanın tamamını oku. Tasarım kararlarında bu dosyadaki tanımlara sadık kal;
> bir şeyi değiştirmek gerekirse önce bu dosyayı güncelle.

---

## 1. Ders ve Teslim Bilgileri

- **Ders:** CSE 476/575 — Fall 2026, Prof. Dr. Hasari Çelebi (GTÜ)
- **Ekip:** Ahmet Faruk Kemal Keskinsoy, Buse Koca, Taha Emirhan İldeş
- **Ödev konusu:** Bugünkü İnternet insanlar için tasarlandı; yeni nesil İnternet AI ajanları için tasarlanacak.
  İnternet katmanlarından birini (veya yeni bir katmanı) AI ajanlarına göre yeniden tasarla. Konu AI/ML + mobil haberleşme ağları ekseninde olmalı. **Kod yazmak zorunlu.**
- **Değerlendirme:**
  | Teslim | Puan | Tarih |
  |---|---|---|
  | Proposal (1 sayfa + 1 şekil) | 10 | 19 Ekim 2026 — teslim edildi |
  | Sunum (≤ 30 dk) | 30 | Dönemin son 7 haftası, derste |
  | **Final raporu** (tüm sonuçlar **ve tüm kodlar tek raporda**) | **60** | **25 Aralık 2026** |
- **İç takvim:** simülasyon + deneyler **5 Aralık**'a kadar biter; 6–25 Aralık analiz ve rapor.

> ⚠️ Kodun tamamı final raporuna eklenecek. Bu yüzden kod **okunaklı, kısa ve iyi yorumlanmış** olmalı.
> Gereksiz soyutlama, framework kalabalığı ve kullanılmayan kod yazma. Hedef: toplam ~1500–2500 satır Python.

---

## 2. Proje: Ne Öneriyoruz?

### 2.1 Problem

Bugünün İnterneti insan merkezlidir: **IP adresi bir host'un nerede olduğunu söyler, ne yapabildiğini değil.**
AI ajanlarından oluşan bir İnternette istemci belirli bir makineyi istemez; şunu ister:

> "50 ms içinde *object detection* yapabilen **herhangi bir** ajan."

Bugün bu iş şöyle yapılır: dizin/DNS sorgusu → sabit bir IP'ye çözümleme → IP yönlendirme. Bunun sorunları:

1. **Ek round-trip** (dizin sorgusu her yeni istekte/önbellek süresi dolunca gecikme ekler).
2. **Tek hata noktası** (merkezi dizin).
3. **Yük ve QoS'u görmez**: dizin, ajan meşgul olsa bile aynı adresi döner.
4. **Mobilitede bozulur**: handover sonrası kullanıcı, yeni baz istasyonunda boşta duran aynı yetenekli bir ajan olsa bile hâlâ eski, uzak sunucuya gider.
5. **Arıza toleransı zayıf**: ajan çökünce istemci timeout bekler, tekrar dizine sorar, dizin de arızayı ancak health-check ile öğrenir.

### 2.2 Çözüm: Yetenek = Adres

Ağ katmanını yeniden tasarlıyoruz: **yeteneğin kendisi adres olur.** IP ile Veri Bağı katmanı arasına değil, IP'nin yerine geçen yeni bir **Capability Network Layer** öneriyoruz.

Ajan-merkezli protokol yığını:

| Katman | Rolü |
|---|---|
| Application | AI ajanları, görev niyetleri (intents) |
| Transport | Güvenilir görev oturumları |
| **YENİ: Capability Network Layer** | **Yetenek adresleme + semantik yönlendirme** |
| Data Link | 5G NR / Wi-Fi MAC |
| Physical | Radyo kanalı |

### 2.3 Tasarımın Bileşenleri

1. **Yetenek adresleme (capability addressing):** Ajanlar yaptıkları işle adreslenir (`object_detection`, `translation` …) + QoS öznitelikleri (gecikme, yük, güven). Opsiyonel **semantik ön-uç**, serbest metin niyetini ("bu videoyu çevir ve özetle") text embedding'leriyle en yakın yeteneğe eşler.
2. **CAP paket başlığı:** Hedef IP adresinin yerini şunlar alır: istenen yetenek/niyet, QoS kısıtları (max gecikme, min güven, maliyet), kaynak Agent-ID, Flow-ID, TTL.
3. **Kontrol düzlemi — CAP-ADV (Capability Advertisement):** Ajanlar yeteneklerini ve yüklerini periyodik olarak duyurur; router'lar bunları **Capability Routing Table (CRT)** içinde toplar. Yetenek isimleri hiyerarşiktir ve **IP prefix aggregation'ın karşılığı** olarak birleştirilebilir (`vision/object_detection` + `vision/image_captioning` → `vision/*`).
4. **Öğrenen yönlendirme (veri düzlemi):** Her router bir **Q-tablosu `Q(capability, next_hop)`** tutar ve gözlenen gecikme, yük ve görev başarısından hangi yönün bir yeteneğe en iyi hizmet ettiğini öğrenir (**Q-routing**, Boyan & Littman 1994).
5. **Failover ve mobilite:** Seçilen ajan çökerse veya QoS sınırını ihlal ederse router, **istemcide hiçbir değişiklik olmadan** eşleşen başka bir ajan seçer. Handover veya ajan göçünden sonra **yeniden adreslemeye gerek yoktur**, yalnızca yeni bir duyuru yeterlidir.

### 2.4 Mimari (Proposal Şekil 1'in özeti)

```
Requester Agent (UE)                 Capability Router @ gNB/MEC                 Agents
"translate & summarise   --CAP-->   ┌──────────────────────────────┐   ----->   speech_to_text
 this video"             data plane │ CRT: capability → next hops  │            translation
                                    │ Capability Matcher (+embed.) │   ====>    summarization  (ML-seçilen yol)
CAP Header:                         │ Q-learning Forwarding Engine │            object_detection
 requested capability + intent      │ CAP-ADV daemon               │   <- - -   (CAP-ADV: yetenek + yük + QoS)
 QoS: max latency, min trust, cost  └──────────────────────────────┘
 Src Agent-ID | Flow-ID | TTL
 Payload (task data)
```

---

## 3. Final Raporun Kapsamı (kodun neye hizmet ettiği)

Ana katkı **katman tasarımı ve analizi**dir; simülasyon tasarımı **doğrulamak** içindir. Rapor:

- (I) tam protokol spesifikasyonu: adresleme şeması, CAP başlık formatı, CAP-ADV mesajları, yönlendirme algoritması;
- (II) yeni katmanın ajan-merkezli yığındaki yeri, Transport ve Data Link ile etkileşimi;
- (III) IP yönlendirme ve ilgili çalışmalarla karşılaştırma (ICN/NDN, intent-based networking, Q-routing, ajan iletişim protokolleri);
- (IV) ölçeklenebilirlik, mobilite, güvenlik/güven ve açık problemler analizi;
- **simülasyon sonuçları + tüm kod.**

Simülasyondaki veri yapıları (CAP header, CAP-ADV mesajı, CRT) rapordaki protokol spesifikasyonuyla **birebir aynı alanlara** sahip olmalı; böylece kod spesifikasyonun çalışan bir referansı olur.

---

## 4. Simülasyonun Amacı

Hafif bir Python simülasyonuyla şunu göstermek:

> **CAP routing (yetenek adresleme + Q-learning)**, **IP routing + merkezi dizin** baseline'ına göre
> normal yük, yoğun yük, ajan arızası ve kullanıcı mobilitesi altında
> daha düşük uçtan uca gecikme, daha yüksek görev başarı oranı ve daha iyi yük dengesi sağlar.

Ölçülecek metrikler (proposal'da taahhüt edilen): **uçtan uca gecikme, görev başarı oranı, hop sayısı, yük dengesi.**
Ek olarak (rapor analizi için): kontrol trafiği yükü, CRT boyutu (aggregation etkisi), öğrenme yakınsaması, failover süresi.

---

## 5. Teknoloji ve Kurallar

- Python 3.11+, `networkx`, `numpy`, `matplotlib`, `pyyaml`, `pytest`. Gerekirse `pandas` (sonuç tabloları).
- Semantik ön-uç için: `scikit-learn` (TF-IDF, varsayılan) ve **opsiyonel** `sentence-transformers` (kuruluysa kullan, değilse TF-IDF'e düş).
- **SimPy kullanma**; `heapq` tabanlı ~50 satırlık kendi discrete-event motorumuzu yazıyoruz (raporda açıklaması kolay).
- **Her şey seed'li ve tekrarlanabilir** olmalı: tek bir `numpy.random.Generator` simülasyona enjekte edilir; global `random` kullanılmaz.
  Bu tek seed'den `simulation.make_streams()` ile adlandırılmış alt akışlar türetilir (`topology`, `agents`, `users`, `routing`); böylece yöntemin rastgele seçimleri topolojiyi, ajan yerleşimini ve istek varışlarını kaydırmaz (common random numbers — yöntemler aynı iş yükünü görür).
- Tüm parametreler `configs/*.yaml` içinde; kodda sihirli sayı olmasın.
- Zaman birimi: **milisaniye (ms)**, float.
- Tip ipuçları + `dataclass` kullan. Docstring'ler kısa ve Türkçe veya İngilizce (tutarlı ol — **İngilizce önerilir**, rapor İngilizce).
- Grafikler rapora girecek: `results/figures/` altına hem `.png` (300 dpi) hem `.pdf` kaydet, eksen etiketleri birimli, renkler tutarlı (her yöntem her grafikte aynı renk).

---

## 6. Repo Yapısı

```
.
├── CLAUDE.md                  # bu dosya
├── README.md                  # kurulum + nasıl çalıştırılır (kısa)
├── requirements.txt
├── configs/
│   ├── base.yaml              # ortak parametreler
│   ├── normal.yaml            # senaryo override'ları
│   ├── heavy.yaml
│   ├── failure.yaml
│   └── mobility.yaml
├── capnet/                    # simülasyon paketi
│   ├── __init__.py
│   ├── engine.py              # discrete-event motoru (heapq)
│   ├── packets.py             # CAPHeader, CAPPacket, CapAdv (protokol veri yapıları)
│   ├── capabilities.py        # yetenek isim uzayı, hiyerarşi, prefix eşleştirme/aggregation
│   ├── topology.py            # NetworkX topolojisi (core / aggregation / gNB-MEC)
│   ├── agents.py              # AI ajanı modeli (kuyruk, servis süresi, güven, arıza)
│   ├── users.py               # UE'ler, istek üretimi, mobilite/handover
│   ├── crt.py                 # Capability Routing Table + CAP-ADV yayılımı
│   ├── qrouting.py            # Q(capability, next_hop) tablosu ve güncelleme kuralı
│   ├── router.py              # Capability Router (matcher + forwarding + failover)
│   ├── baseline.py            # IP + merkezi dizin baseline'ı
│   ├── semantic.py            # serbest metin niyet → yetenek eşleştirme
│   ├── metrics.py             # metrik toplama, Jain indeksi, özet istatistik
│   └── simulation.py          # her şeyi kuran ve çalıştıran Simulation sınıfı
├── experiments/
│   ├── run_scenario.py        # tek senaryo × tüm yöntemler × N seed
│   ├── run_all.py             # 4 senaryonun hepsi
│   ├── sweep_load.py          # yük taraması (λ ekseni)
│   ├── ablation.py            # step 8: α×ε, CAP-ADV periyodu, aggregation, ölçek (Waxman)
│   ├── semantic_eval.py       # step 9: niyet eşleme doğruluğu + cap_q_semantic (4 senaryo)
│   └── plot_results.py        # results/*.csv → results/figures/*
├── results/                   # (git'e yalnızca küçük CSV'ler + figürler)
└── tests/
    ├── test_engine.py
    ├── test_capabilities.py
    ├── test_model.py          # config, topology, agents, users
    ├── test_crt.py
    ├── test_qrouting.py
    ├── test_semantic.py
    ├── test_experiments.py    # runners + figures on short runs
    └── test_end_to_end.py
```

---

## 7. Sistem Modeli (Simülasyonun Detaylı Tanımı)

### 7.1 Topoloji (`topology.py`)

Mobil kenar ağını temsil eden **3 katmanlı, ~20 router**'lık bir topoloji:

| Katman | Sayı | Açıklama |
|---|---|---|
| Core | 4 | Tam bağlı (mesh), bağlantı gecikmesi 5–10 ms |
| Aggregation | 6 | Her biri 2 core'a bağlı, 2–5 ms |
| Edge (gNB + MEC) | 10 | Her biri 1–2 aggregation'a bağlı, 1–3 ms; ayrıca komşu gNB'lerle (halka) ara bağlantı, 1–2 ms |

- Her kenarın `delay_ms` ve `bandwidth` özniteliği olsun (bandwidth şimdilik sadece serileştirme gecikmesi için: `size_bytes*8/bw`).
- Router başına sabit işleme gecikmesi: `router_proc_ms` (ör. 0.05 ms).
- Topoloji seed ile deterministik üretilsin; `topology.draw()` ile rapor için bir şekil çizilebilsin (katmanlar renkli, ajanlar simgeyle).
- Gecikmeler config'ten; varsayılan değerler yukarıdaki aralıklarda uniform.
- İsteğe bağlı: `topology.type: waxman` ile rastgele bir alternatif (ölçeklenebilirlik deneyi için `n_routers` parametrik).

### 7.2 Yetenekler (`capabilities.py`)

Hiyerarşik, `/` ile ayrılmış isimler:

```
vision/object_detection
vision/image_captioning
language/translation
language/summarization
speech/speech_to_text
```

- `matches(requested, advertised)`: tam eşleşme veya prefix (`vision/*` ⊇ `vision/object_detection`).
- `aggregate(names)`: aynı üst dala ait girişleri `vision/*` gibi birleştir (CRT aggregation için).
- Her yeteneğin `base_service_ms` değeri (ör. object_detection 20 ms, translation 15 ms, summarization 40 ms, speech_to_text 30 ms, captioning 25 ms) ve istek popülerlik dağılımı (Zipf benzeri) config'ten.

### 7.3 Ajanlar (`agents.py`)

```python
@dataclass
class Agent:
    agent_id: str
    capability: str          # ör. "vision/object_detection"
    router: str              # bağlı olduğu gNB/MEC veya core router
    service_ms_mean: float   # base_service_ms * hız katsayısı (heterojen: 0.5x–2x)
    n_servers: int           # paralel işleme kapasitesi (1–4)
    trust: float             # 0..1
    cost: float
    alive: bool = True
    queue: deque             # bekleyen görevler
```

- Servis süresi: üstel veya log-normal (`service_dist` config'ten), ortalama `service_ms_mean`.
- Kuyruk: FIFO, `n_servers` paralel sunucu (M/M/c benzeri). Kuyruk kapasitesi `max_queue`; dolarsa görev **reddedilir** (drop → başarısız).
- `load()` = (meşgul sunucu + kuyruktaki görev) / n_servers.
- Ajanlar **heterojen** dağıtılır: her yetenek için 2–4 ajan, bazıları edge MEC'lerde (yakın, küçük kapasite), bazıları core/aggregation'da (uzak, büyük kapasite). Yerleşim seed'li.
- Arıza: `fail(t)` → `alive=False`, kuyruktaki görevler kaybolur (başarısız sayılır). `recover(t)` opsiyonel.

### 7.4 Kullanıcılar ve İstekler (`users.py`)

- `n_users` UE (ör. 60), her biri bir gNB'ye bağlı (başlangıçta uniform rastgele).
- Her UE Poisson süreciyle istek üretir; oran `lambda_per_user` (istek/s). Toplam yük, senaryo ile ayarlanır.
  - **Yük tanımı (`users.load_factor`):** `lambda_per_user: null` ise toplam oran, **darboğaz yeteneğin** kullanımı `load_factor` olacak şekilde seçilir:
    `ρ_c = λ·p_c / C_c`, `C_c = Σ n_servers / service_ms_mean` (c'nin ajanları), `λ = load_factor · min_c(C_c / p_c)`.
    Böylece ideal yük dengelemede hiçbir yetenek `load_factor`'ü aşmaz (toplam kapasite oranıyla tanımlansaydı Zipf popülerliği yüzünden popüler yetenek %40 "normal" yükte bile taşabilirdi). Hotspot bunun üzerine ek yük bindirir.
  - **Hotspot:** `hotspot.n_gnbs` ardışık gNB (halkada komşu) sıcak bölgedir; buradaki UE'lerin isteklerinin `fraction` kadarı `hotspot.capability`'ye gider.
- Her istek: yetenek (popülerlik dağılımından), QoS (`max_latency_ms` yeteneğe göre, ör. base_service × 3 + 30 ms; `min_trust`), `size_bytes`.
- **UE–gNB radyo bağlantısı:** sabit + küçük rastgele gecikme (`radio_ms`, ör. 2 ± 1 ms). Fiziksel katmanı modellemiyoruz.
- **Mobilite:** UE'ler `handover_interval_ms` sürede bir (üstel) komşu bir gNB'ye geçer (gNB halkası/komşuluğu üzerinde rastgele yürüyüş). Mobility senaryosunda aktif.
- **Ajan göçü (`migration`):** mobility senaryosunda edge (MEC) ajanları `migration.interval_ms` (üstel, ort. 10 s) sürede bir komşu gNB'ye taşınır (canlı göç: kuyruk ajanla gider). Taşınan ajanın adresi değişir. Göçler `migration` rastgele akışından gelir, her yöntemde aynıdır. Sebep: yalnız UE handover'ı bu topolojide baseline'ı zorlamıyordu (komşu gNB'ler 1–2 ms; `history.txt` madde 17c).

### 7.5 Bir isteğin yaşam döngüsü (ortak)

```
UE ──radio──> ingress gNB ──(yöntem-özel yönlendirme)──> ajanın router'ı ──> Agent kuyruğu
   <──────────────────────── yanıt (en kısa yol) ─────────────────────────────── servis bitti
```

- **Uçtan uca gecikme** = istek oluşturulduğu andan yanıt UE'ye ulaşana kadar geçen süre (dizin sorgusu, ileri yol, kuyruk bekleme, servis, dönüş yolu dahil).
- Yanıt dönüş yolu: her iki yöntemde de ajanın router'ından UE'nin **o anki** gNB'sine en kısa yol (adil karşılaştırma).
- **Başarı:** yanıt `max_latency_ms` içinde ulaştıysa **ve** ajan `min_trust`'ı sağlıyorsa başarılı. Drop, TTL aşımı, ajan arızası, deadline aşımı → başarısız (nedeni kaydedilsin).
- Global bir **request timeout** (ör. `2 × max_latency_ms`): bu süre dolunca istek başarısız kapatılır (sonsuz bekleme yok).
- İstekler `sim_time_ms`'de üretilmeyi bırakır; motor en uzun timeout kadar daha çalışır, böylece her istek kapanır (toplam = başarılı + başarısız).
- Bu yaşam döngüsü `simulation.Simulation` içindedir; yöntemler yalnızca `simulation.Method` kancalarını (`on_request`, `on_ingress`, `on_task_done`, `on_task_lost`, `on_timeout`) uygular ve isteği `sim.deliver(req, agent)` ile ajana teslim eder. Böylece tüm yöntemler aynı şekilde ölçülür.

---

## 8. Önerilen Yöntem: CAP Routing

### 8.1 Protokol veri yapıları (`packets.py`) — rapordaki spesifikasyonla aynı

```python
@dataclass
class QoS:
    max_latency_ms: float
    min_trust: float = 0.0
    max_cost: float = float("inf")

@dataclass
class CAPHeader:
    capability: str          # istenen yetenek (veya semantik eşleşme sonucu)
    intent: str | None       # opsiyonel serbest metin niyet
    qos: QoS
    src_agent_id: str        # isteyen UE/ajan
    flow_id: int
    ttl: int                 # her hop'ta 1 azalır; 0 → drop
    # simülasyon içi yardımcı alanlar (protokolün parçası değil, raporda belirt):
    hops: list[str]          # izlenen yol (loop tespiti + hop sayısı metriği)
    created_ms: float
    retries: int = 0

@dataclass
class CapAdv:                # CAP-ADV mesajı
    origin_router: str
    seq_no: int                  # gönderen başına sayaç (eski/sırası bozuk duyurular atılır)
    entries: list[CapAdvEntry]   # her yetenek (veya prefix) için: capability, best_load, est_latency_ms, min_hops, max_trust
```

CAP-ADV mesajı ve CAP başlığı için ayrıca **bayt cinsinden boyut** hesaplayan bir fonksiyon yaz (rapordaki başlık formatı tablosu + kontrol trafiği yükü metriği için). Alan boyutlarını config'ten al (ör. capability ID 4 B hash, QoS 8 B, Agent-ID 8 B, Flow-ID 4 B, TTL 1 B).

### 8.2 Kontrol düzlemi: CAP-ADV ve CRT (`crt.py`)

- Her `adv_period_ms`'de (ör. 100 ms) her ajan, bağlı olduğu router'a `(capability, load, est_service_ms, trust, alive)` bildirir.
- Router'lar **distance-vector** tarzında komşularına CAP-ADV gönderir: her yetenek (veya aggregate) için en iyi `est_latency_ms` = komşudan gelen tahmin + bağlantı gecikmesi, `min_hops`, `best_load`.
- **CRT girdisi:** `capability_prefix → {next_hop: (hops, est_latency_ms, load, trust, last_update_ms)}`.
- Girdiler `adv_timeout_ms` (ör. 3 × adv_period) içinde yenilenmezse silinir → **ajan arızası kontrol düzleminden bu şekilde öğrenilir.**
- CAP-ADV tam tablodur: bir komşunun duyurusunda artık olmayan yetenek için o komşu üzerinden giden yol **hemen** geri çekilir (implicit withdrawal; timeout'u beklemez).
- `est_latency_ms` = o yön üzerinden görevin **boş ajanda** tamamlanma süresi (ağ + servis); yerel ajan için `service_ms_mean`. Q-routing'in warm-start değeri budur. Yük ayrı alanda (`best_load`) taşınır; anlık kuyruk gecikmesini Q-routing öğrenir.
  - **Neden kuyruk metriğe girmiyor:** yük her periyotta inip çıktığı için metrik sürekli yükselir; yükselen DV metriği ≥3 router'lık döngülerde eski düşük tahminleri dolaştırır (count-to-infinity, "hayalet rota"). Ölçüm (seed 1, normal, 30 s): yüke bağlı metrikle `cap_static` isteklerinin ~%10'u `ttl`/`no_route` ile düştü. Raporda kontrol/veri düzlemi iş bölümü olarak anlatılacak.
- Split horizon (bir girişi geldiği komşuya geri duyurma) ile döngüleri azalt. Split horizon'ın engelleyemediği ≥3 router'lık döngülerde count-to-infinity, `cap.ttl` kadar hop sınırıyla durur (bir yeteneğin tüm ajanları ölürse yollar ~2 s'de her yerden silinir — raporda açık problem; anycast hedefler için DSDV tarzı seq-no doğrudan uygulanamıyor).
- **Aggregation (opsiyonel, config `cap.aggregate: true`)**: core router'lar alt dallarda aynı üst dalı (`vision/*`) tek girdi olarak tutar. **CRT boyutunu** aggregation açık/kapalı ölç.
  - **Doğruluk kuralı:** core router, X komşusu üzerinden giden yolları ancak X dalın bildiği **tüm** üyelerini sunuyorsa `vision/*`'a birleştirir; metrikler muhafazakârdır (en kötü gecikme/hop/yük, en düşük güven). Böylece `vision/*` ile X'e giden her istek X'in arkasında bir ajan bulur.
  - **Özetleme:** dalın tüm üyelerine ulaşabilen core router yalnızca `vision/*` duyurur. Core dışı router'lar aldıkları `vision/*`'ı bildikleri üyelere geri açarak duyurur → hassasiyet kaybı core'da kalır, edge tabloları büyümez.
  - Seed 1 ölçümü: core CRT 121 → 73 girdi, toplam 454 → 382, CAP-ADV baytı −%8.
- Kontrol mesajları da ağda gecikmeyle taşınır (event olarak), anında değil; sayıları ve baytları `metrics`'e yazılır.

### 8.3 Veri düzlemi: Q-routing (`qrouting.py`, `router.py`)

Her router `x`, her yetenek `c` ve her aday next-hop `y` için **maliyet tahmini** tutar:

> `Q_x(c, y)` = "paketi `y` üzerinden gönderirsem görevin tamamlanmasına kalan tahmini süre (ms)". **Küçük olan iyidir.**

**Aday kümesi (action set):** CRT'de `c` ile eşleşen next-hop'lar + router'a bağlı yerel ajanlar (`local:<agent_id>` aksiyonu). CRT, aday kümesini kısıtlar; Q ise aralarından seçim yapar. `hops` listesinde olan (döngü yaratacak) komşular elenir.

**Başlangıç değeri (warm start):** `Q_x(c, y) = CRT.est_latency_ms(c, y)`; yerel ajan için `beklenen kuyruk + servis süresi`.

**Seçim politikası:** ε-greedy (`epsilon` ör. 0.05–0.1, opsiyonel olarak zamanla azalan) üzerinde `argmin_y Q_x(c, y)`.
QoS filtreleme: `trust < min_trust` olan yerel ajanlar ve CRT'de `max_trust < min_trust` olan yönler aday dışı.

**Güncelleme (Boyan & Littman Q-routing, yetenek hedefli):**
Paket `x`'ten `y`'ye gönderildiğinde, `y` geri bildirim olarak kendi en iyi tahminini döner:

```
t = y'nin en iyi tahmini = min_z Q_y(c, z)
s = bağlantı gecikmesi (x→y) + y'deki işleme/kuyruk gecikmesi
Q_x(c, y) ← Q_x(c, y) + α · (s + t − Q_x(c, y))
```

- `y` paketi yerel bir ajana verirse, `t` = ajanın o anki beklenen bekleme + servis süresi (tahmin), görev bitince **gerçek** kuyruk + servis süresiyle yerel aksiyon güncellenir.
- **Yerel aksiyonların toparlanması:** router her `adv_period_ms`'de bağlı canlı ajanlarının `expected_response_ms()` raporunu yerel aksiyona örnek olarak verir. Bu olmadan, anlık yığılmada şişen bir yerel Q'dan herkes kaçar, ona trafik gitmediği için de hiç düzelmez (ölçüm: normal senaryoda başarı 0.87 → 0.92).
- **Çıkmaz sokak:** ziyaret edilmemiş aday kalmazsa paket bir önceki router'a geri gönderilir (backtracking; TTL harcar), Q-ack'teki `penalty_ms` o yönü cezalandırır.
- Q tablosu CRT ile senkron tutulur: CRT'de olmayan aksiyon unutulur, geri gelen rota warm-start'tan başlar.
- **`cap_q`'da yük eşiği denendi, eklenmedi:** Q seçiminden önce `load ≥ eşik` yönleri elemek (hepsi yüklüyse hepsi aday) her senaryoda başarıyı düşürdü (3 seed, 30 s; eşiksiz / 1.0 / 2.0): normal 0.940 / 0.902 / 0.927, heavy 0.795 / 0.721 / 0.750, failure 0.815 / 0.755 / 0.801, mobility 0.945 / 0.908 / 0.929. Neden: duyurulan yük 100 ms'ye kadar eski ve yönün yalnızca en iyi ajanını temsil eder; Q bunu paket geri bildiriminden daha taze öğrenir, eşik ise Q'nun iyi bildiği yönleri keser (hop sayısı 2.8 → 3.4–4.7).
- **α × ε taraması (step 8, 5 seed, `fig_ablation_alpha_eps`):** normal α'ya duyarsız, ε ile düşüyor; heavy α ve ε ile artıyor (0.3/0.05: 67.8 → 0.7/0.15: 71.7). Ekip kararıyla **α 0.3 → 0.5** (normal −0.2, heavy +1.9 puan; ε = 0.05 kaldı); tüm sonuçlar yeniden koşuldu (`history.txt` madde 21–22).
- **ε = 0.05 sabit.** Tarama (3 seed): yüksek ε heavy'de iyi, normal/mobility'de kötü; uyarlanabilir ε (tahmin hatasına orantılı) denendi, senaryoları ayırt edemedi (her yerde ε ≈ 0.10), eklenmedi. Ayrıntılar `history.txt` madde 12–13.
- **Zamanla toparlanma (ablation, varsayılan kapalı, `cap.q.recovery_ms`):** güncellenmeyen Q, CRT tahminine üstel olarak geri çekilir (Predictive Q-routing fikri). Ölçüm (3 seed, 30 s, başarı; kapalı / 3000 / 1000 / 300 ms): normal 0.940 / 0.892 / 0.839 / 0.792, heavy 0.795 / 0.766 / 0.747 / 0.704; failure ve mobility'de de aynı eğilim. Neden: hedef (boş ajan tahmini) fazla iyimser. Kaçınılan aksiyonların çoğu haklı olarak kaçınılmış (küçük kapasiteli ya da uzak), toparlanma router'ları periyodik olarak bunlara yığıyor. "Yoğunluk geçti ama unutuldu" durumunu yerel ajan raporları + ε keşfi zaten karşılıyor.
- **Başarısızlık cezası:** ajan ölü/reddetti/QoS ihlal ettiyse ilgili aksiyon `Q ← Q + α·(penalty_ms − Q)` ile cezalandırılır (`penalty_ms` ör. 500).
- Geri bildirim mesajları (Q-routing "ack"leri) ihmal edilebilir boyutta kabul edilebilir ama **sayıları** kontrol yükü metriğine eklensin.
- `α` (0.5), `epsilon`, `penalty_ms` config'ten. **Ablation** için bunlar taranabilsin.

### 8.4 Failover

- Router bir paketi ölü bir yerel ajana gönderirse (veya ajan kuyruğu doluysa) → o aksiyonu cezalandır, paketi **aynı router'da yeniden yönlendir** (aynı yetenekli başka bir aday). İstemci hiçbir şey yapmaz.
- `retries` sınırı (ör. 3); aşılırsa başarısız.
- Arızayı üst akış router'lar iki yoldan öğrenir: (1) Q geri bildirimi/ceza, (2) CRT girdisinin zaman aşımı.
- **Failover süresi** metriği: arıza anından itibaren o yetenek için başarı oranının arıza öncesi seviyenin %90'ına dönmesine kadar geçen süre.

### 8.5 Mobilite

UE handover yaptığında yeni isteklerin ingress'i yeni gNB'dir. CAP'te istek doğrudan yeni gNB'nin CRT/Q tablosuyla yönlendirilir → yakındaki ajan bulunur. **Yeniden adresleme yok.** **Ajan göçü:** eski router yerel rotayı hemen siler, ajan yeni router'a hemen duyurur (`ControlPlane.move`); sonraki CAP-ADV'ler değişikliği yayar. Baseline'da ajan dizine yeniden kaydolur (yol gecikmesi kadar sonra geçerli), ama istemciler önbellekteki eski adresi `dns_ttl_ms` boyunca kullanır; eski adrese giden istek anında "unreachable" alır (`agent_moved`, timeout beklemez — baseline'a cömert), başarısız olur ve önbellek girdisini siler.

---

## 9. Karşılaştırılan Yöntemler

| Kod adı | Açıklama | Neden var |
|---|---|---|
| `ip_directory` | **Baseline:** IP + merkezi dizin | Proposal'daki ana karşılaştırma |
| `cap_static` | CAP adresleme + CRT, ama Q-learning yok: CRT'de en düşük `est_latency`, duyurulan yükü kullanarak (`cap.static_load`); failover `cap_q` ile aynı | **Ablation:** "yükü duyurmak yeterli mi, öğrenmek mi gerekiyor?" |

**`cap_static` ve yük (`cap.static_load`):** `none` yükü yok sayar (herkes aynı en hızlı ajana yığılır), `threshold` (varsayılan) `load >= load_threshold` olan yönleri eler, hepsi yüklüyse en az yüklüyü seçer, `weighted` `est × (1 + load)` en küçüğünü seçer. Ölçüm (3 seed, 30 s, başarı; none / threshold / weighted / `cap_q`): normal 0.744 / 0.860 / 0.837 / 0.940, heavy 0.417 / 0.645 / 0.620 / 0.795, failure 0.640 / 0.736 / 0.692 / 0.815, mobility 0.749 / 0.860 / 0.840 / 0.945. Yük `k / n_servers` (n ≤ 4) olduğundan eşik 0.8 ile 1.0 aynı sonucu verir.
| `cap_q` | **Önerilen:** CAP + CRT + Q-routing + failover | Ana yöntem |
| `cap_q_semantic` | `cap_q` + serbest metin niyetten yetenek çıkarımı | Opsiyonel; semantik ön-uç doğruluğu + ek gecikme |

### 9.1 Baseline: IP + merkezi dizin (`baseline.py`) — **adil kurulmalı**

- **Dizin sunucusu** bir core router'da durur. Her ajan başlangıçta `(capability → IP/router)` kaydı yapar.
- İstemci yeni bir yetenek için ilk istekte **dizine sorgu** gönderir (UE → dizin → UE round-trip, gerçek yol gecikmesiyle) + `directory_proc_ms`.
- Dizin, **istemcinin kayıt anındaki konumuna en yakın** ajanı döner (gerçekçi DNS-tabanlı GSLB davranışı). Yükü görmez.
- İstemci sonucu `dns_ttl_ms` (ör. 30 s) boyunca önbelleğe alır → handover sonrası da eski çözümlemeyi kullanır.
- Aynı UE'nin aynı yetenek için uçuşta bir sorgusu varsa yeni istekler yeni sorgu açmaz, o cevabı bekler (gerçek DNS çözümleyicileri gibi).
- Veri yolu: ingress'ten hedef router'a **en kısa yol (Dijkstra, delay ağırlıklı)** — klasik IP.
- Arıza: istek timeout olursa istemci önbelleği siler, dizine tekrar sorar. Dizin ölü ajanları ancak `health_check_period_ms` (ör. 5 s) ile fark eder; o zamana kadar ölü ajanı dönmeye devam edebilir.
- Opsiyonel güçlü baseline `ip_directory_lb`: dizin, kayıtlı ajanlar arasında round-robin yapar (daha adil bir rakip; raporda "en iyi ihtimalle bile" argümanı için faydalı).

> Baseline'ı kasten zayıf kurma. Raporda baseline varsayımlarını açıkça yazacağız; hakem/hocanın "baseline'a haksızlık" itirazına karşı parametreler (TTL, health check) makul ve config'te görünür olmalı.

---

## 10. Senaryolar (`configs/*.yaml`)

| Senaryo | Ayar | Beklenen gözlem |
|---|---|---|
| **normal** | Toplam yük ≈ toplam ajan kapasitesinin %40'ı | CAP hafif daha iyi (dizin RTT'si yok) |
| **heavy** | Yük ≈ %85–95 + bir yetenekte hotspot (bir bölgedeki UE'ler aynı yeteneği yoğun ister) | `cap_q` yükü dağıtır; baseline'da en yakın ajan tıkanır, başarı düşer |
| **failure** | t = T/3'te en popüler yeteneğin **en büyük kapasiteli** ajanı çöker (2 ajan çökünce kalanlar taşıyor, ρ ≤ 3; senaryo failover yerine kapasite kaybını ölçüyordu — `history.txt` madde 20) (kurbanlar her yöntemde aynı olsun diye "en yoğun" değil; yeteneğin en az bir ajanı hep ayakta kalır) (opsiyonel: t = 2T/3'te geri gelir) | `cap_q` hızla failover; baseline timeout + health-check süresi kadar kayıp |
| **mobility** | UE'ler sık handover yapar (ort. 3 s) + edge ajanları komşu MEC'lere göç eder (ort. 10 s) | Baseline eski adrese gider (`agent_moved`); CAP yeniden adreslemeden ajanı yeni yerinde bulur |

- Simülasyon süresi `sim_time_ms` (ör. 60 000 ms), ilk `warmup_ms` (ör. 5 000 ms) metriklere dahil edilmez (Q öğrenmesi + CRT yakınsaması için).
- Her senaryo × her yöntem × **en az 5 seed** (tercihen 10). Sonuçlarda ortalama ± %95 güven aralığı.
- **Yük taraması** (`sweep_load.py`): yük %20 → %100 aralığında; x ekseni yük, y ekseni gecikme/başarı — raporun en güçlü grafiği bu olacak.

---

## 11. Metrikler ve Çıktılar (`metrics.py`, `plot_results.py`)

Her istek için bir kayıt tut (`RequestRecord`: id, yöntem, yetenek, ingress, seçilen ajan, hop sayısı, e2e gecikme, bileşenleri (dizin/ileri yol/kuyruk/servis/dönüş), başarı, başarısızlık nedeni, retry sayısı, zaman damgası).

**Ana metrikler (proposal'da taahhüt edildi):**
1. **Uçtan uca gecikme**: ortalama, medyan, p95, p99 + CDF. Cevap alan **tüm** istekler üzerinden (zamanında veya geç); cevapsız kalanlar yalnızca başarı oranına girer — böylece en yavaş istekleri düşüren yöntem ödüllendirilmez.
2. **Görev başarı oranı**: deadline içinde tamamlanan / toplam.
3. **Hop sayısı**: ortalama (sadece ileri yol, router hop'ları).
4. **Yük dengesi**: ajan kullanım oranları üzerinde **Jain fairness indeksi** (yetenek bazında, sonra ortalama) + ajan kullanım dağılımı.

**Ek metrikler (rapor analizi için):**
5. Kontrol yükü: CAP-ADV mesaj sayısı/bayt, Q-ack sayısı; baseline için dizin sorgu sayısı/bayt.
6. CRT boyutu (router başına girdi), aggregation açık/kapalı.
7. Öğrenme yakınsaması: zamana göre kayan pencere (ör. 1 s) ortalama gecikme.
8. Failover süresi (failure senaryosu): zamana göre başarı oranı grafiği, arıza anı dikey çizgiyle.
9. Gecikme bileşenleri (yığılmış bar): dizin / ağ / kuyruk / servis — "kazanç nereden geliyor" sorusunu cevaplar.

**Üretilecek figürler (minimum set):**
- `fig_topology` — topoloji + ajan yerleşimi
- `fig_latency_bar` — 4 senaryo × yöntemler, ortalama ve p95 gecikme (hata çubuklu)
- `fig_success_bar` — 4 senaryo × yöntemler, başarı oranı
- `fig_latency_cdf_<senaryo>` — gecikme CDF'leri
- `fig_load_sweep` — yük vs gecikme ve yük vs başarı
- `fig_failure_timeline` — zamana göre başarı oranı (failure senaryosu)
- `fig_mobility_timeline` — handover'lar sonrası gecikme
- `fig_convergence` — Q-learning yakınsaması
- `fig_jain` — yük dengesi
- `fig_latency_breakdown` — gecikme bileşenleri
- `fig_crt_size` — aggregation etkisi
- (opsiyonel) `fig_ablation_alpha_eps` — α ve ε hassasiyeti

Ayrıca `results/summary_<senaryo>.csv` ve raporda doğrudan kullanılabilecek **LaTeX/Markdown tablo** çıktısı (`results/summary_table.md`).

---

## 12. Semantik Ön-uç (`semantic.py`) — opsiyonel, ana işten sonra

- Her yetenek için 5–10 örnek serbest metin niyet (ör. "find the cars in this image" → `vision/object_detection`, "convert this speech to text" → `speech/speech_to_text`).
- Embed et (sentence-transformers `all-MiniLM-L6-v2` varsa; yoksa TF-IDF + cosine), yetenek başına centroid tut, en yakın centroid'e eşle; benzerlik eşiğinin altında kalırsa "eşleşme yok".
- Ayrı bir test setinde **eşleme doğruluğu** + **ek gecikme** ölç; `cap_q_semantic` modunda bu gecikme ingress router'a eklenir.
- Embedding modeli ağ indirimi gerektiriyorsa ve indirilemiyorsa TF-IDF ile devam et, bunu loga yaz.
- **Uygulama (step 9):** UE'ler `cap_q_semantic`'te yetenek adı yerine ayrı tutulan test niyetlerinden birini gönderir (`semantic` rastgele akışı); ingress router eşler, `lookup_ms` ekler (gecikme bileşenlerinde `directory_ms` = ad çözümleme). Eşleşme yoksa `no_match`, yanlış eşleşmede istek yanlış yeteneğe gider ve `wrong_capability` ile başarısız olur (yanlış ajanın kapasitesini de harcar).
- **Ölçüm (TF-IDF karakter 2–4-gram, eşik 0.3; sentence-transformers kurulu değil):** test niyetlerinde doğruluk %96 (25 niyetten 24; "write out what the speaker says in this recording" → captioning), alan dışı niyetlerin hepsi reddedildi, eşleme ~0.5 ms/sorgu. `cap_q_semantic` başarısı (10 seed; `cap_q`'ya göre): normal 0.900 (0.933), heavy 0.601 (0.634), failure 0.857 (0.893), mobility 0.901 (0.933). Kaybın neredeyse tamamı yanlış eşlenen tek niyetten (speech isteklerinin 1/5'i ≈ tüm isteklerin %3'ü); 2 ms ek gecikmenin payı küçük (`fig_semantic`, `history.txt` madde 23).
- Kompozit niyetler ("translate & summarise") kapsam dışı; raporda açık problem olarak anılacak. İstenirse basit bir ayrıştırıcıyla iki ardışık görev zinciri olarak denenebilir (stretch goal).

---

## 13. Geliştirme Sırası (Claude Code için yol haritası)

Her adımı bitirince testleri çalıştır, küçük ve anlamlı commit at.

1. **İskelet:** `requirements.txt`, paket yapısı, `configs/base.yaml`, `engine.py` + `test_engine.py`.
2. **Model:** `capabilities.py`, `topology.py`, `agents.py`, `users.py` (+ testler). Topoloji figürünü üret.
3. **Baseline uçtan uca:** `baseline.py` + `simulation.py` + `metrics.py`. `normal` senaryosu `ip_directory` ile çalışsın, sayılar mantıklı mı kontrol et (kuyruk teorisiyle kaba sağlama: düşük yükte gecikme ≈ ağ + servis).
4. **CAP kontrol düzlemi:** `packets.py`, `crt.py`; CRT'nin yakınsadığını test et (her router her yeteneğe en az bir yol bilir).
5. **`cap_static`**, sonra **`cap_q`** (`qrouting.py`, `router.py`), failover dahil. Döngü olmadığını ve TTL'in çalıştığını test et.
6. **Senaryolar:** `heavy`, `failure`, `mobility` config'leri + `run_scenario.py`, `run_all.py`.
7. **Grafikler:** `plot_results.py` + `sweep_load.py`.
8. **Ablation + aggregation + kontrol yükü** ölçümleri.
9. **Semantik ön-uç** (opsiyonel).
10. **Temizlik:** README, docstring'ler, ölü kodun silinmesi — kod rapora girecek.

**Sağlama kontrolleri (sanity checks), her aşamada:**
- Çok düşük yükte ve arızasız, mobilitesiz durumda `cap_static` ≈ baseline (dizin RTT'si hariç).
- `epsilon=0, alpha=0` ile `cap_q` ≈ `cap_static` davranmalı.
- Toplam istek = başarılı + başarısız (kayıp istek yok).
- Aynı seed → bit-bit aynı sonuç.

## 14. Komutlar

```bash
pip install -r requirements.txt
pytest -q
python -m experiments.run_scenario --config configs/normal.yaml --methods ip_directory cap_static cap_q --seeds 10
python -m experiments.run_all --seeds 10
python -m experiments.sweep_load --seeds 5
python -m experiments.ablation --seeds 5
python -m experiments.semantic_eval --seeds 10
python -m experiments.plot_results
```

## 15. Raporda Dürüst Olmamız Gereken Kısıtlar (kod yazarken de akılda tut)

- Fiziksel/radyo katmanı ve Transport modellenmiyor; radyo sabit gecikme.
- Ajan servis süreleri sentetik dağılımlar, gerçek model çıkarımı değil.
- Güvenlik/güven yalnızca `trust` skoru filtresi olarak modelleniyor; sahte duyuru (malicious CAP-ADV) saldırısı opsiyonel bir deney olabilir: bir router'ın sahte düşük `load` duyurması → Q-routing'in gerçek gecikmeden öğrenerek bunu ne kadar sürede düzelttiği (güçlü bir analiz noktası, zaman kalırsa).
- Ölçek ~20 router; daha büyük ölçek için `waxman` topolojisiyle CRT boyutu/kontrol yükü taraması yapılabilir.
