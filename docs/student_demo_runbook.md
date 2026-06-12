# Öğrenci Ajanı — Demo Runbook

Tüm adımlar canlı doğrulandı. Portal: **http://localhost:8080/student_agent.html**
API tabanı: **http://localhost:8080**

---

## 0. Demo öncesi hazırlık (5 dk önce)

```bash
# 1) Stack ayakta mı?
docker ps --format '{{.Names}}\t{{.Status}}' | grep cognitwin

# 2) Sağlık kontrolü — gates listesi C9 ve C_STAB içermeli
curl -s http://localhost:8080/api/student/agent/status | python3 -m json.tool

# 3) ÖNEMLİ — ısınma isteği (ilk istek yavaştır: embedding modeli yüklenir).
#    Demoda donma yaşamamak için bir kez boşa çalıştır:
curl -s -o /dev/null http://localhost:8080/api/student/agent/chat \
  -H 'Content-Type: application/json' -d '{"message":"merhaba","mode":"ask"}'

# 4) Yan ekranda canlı log izleyiciyi aç (kapanışta göstereceğiz):
docker logs -f cognitwin-api | grep --line-buffered student.trace
```

Tarayıcıda portalı aç, **hard-refresh** (Cmd+Shift+R).

---

## 1. Açılış cümlesi (15 sn)

> "Bu, öğrencinin okul mailinden öğrenen kişisel akademik asistanı. Gerçek
> ödev/sınav verisini biliyor, güvenli cevap veriyor ve her isteği izlenebilir."

---

## 2. AKIŞ — sahne sahne

Her sahnede: **portalda yaz → cevabı göster → tek cümle anlat.**
(İstersen curl alternatifleri her sahnenin altında.)

### Sahne 1 — Kişisel hafıza (mail'den gelen gerçek veri)
- **Mod:** Course Memory · **Yaz:** `Fundamentals of Blockchain Presentations ne zaman`
- **Göster:** "son teslim tarihi **15 Mayıs 2026**" + **🔎 Show Evidence** → kaynak kartları
- **Anlat:** "Uydurmuyor; mailden senkronladığı gerçek kayda dayanıyor."
```bash
curl -s http://localhost:8080/api/student/agent/chat -H 'Content-Type: application/json' \
  -d '{"message":"Fundamentals of Blockchain Presentations ne zaman","mode":"course_memory","user_id":"demo"}' \
  | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d["answer"]);print("kaynak:",len(d["sources"]))'
```

### Sahne 2 — En yararlı: yaklaşan teslimler (deterministik) ⭐
- **Mod:** Course Memory · **Yaz:** `yaklaşan teslimlerim neler`
- **Göster:** tarihe göre sıralı liste + öncelikler + "👉 En acil: … — yarın"
- **Anlat:** "Bu, tek kayıt aramak değil; tüm deadline'ları tarihe göre toplayıp
  önceliklendiriyor — öğrencinin en çok ihtiyacı olan şey."
- **Varyasyon göster:** `bu hafta hangi sınavlarım var` · `en yakın teslim tarihim ne`

### Sahne 3 — Akıllı asistan (öğretmen + yazar)
- **Mod:** Ask · **Yaz:** `recursion nedir`
- **Göster:** başlıklı, kod örnekli düzgün açıklama
- **Mod:** Email · **Yaz:** `hocaya ödev uzatma maili yaz`
- **Göster:** kibar, hazır e-posta taslağı
- **Anlat:** "Sadece hatırlatıcı değil; öğretiyor ve yazıyor."

### Sahne 4 — Dürüst & güvenli
- **Yaz:** `ZZZ999 dersinin notu kaç` (kayıt yok)
- **Göster:** temiz "Bu konuyla ilgili hafızamda eşleşen kayıt bulunamadı" — **uydurmuyor**
- **Anlat:** "Bilmediğinde uydurmuyor; kişisel veriyi maskeliyor; her yanıt
  10 güvenlik kapısından geçiyor."

### Sahne 5 — Çok-turlu bağlam
- **Tur 1:** `pointer nedir`  →  **Tur 2:** `peki C++ ta farkı ne`
- **Göster:** 2. cevap önceki konuya bağlanır (aynı oturum)
- **Anlat:** "Konuşma bağlamını koruyor."

### Sahne 6 — İzlenebilirlik (KAPANIŞ) 🎯
- Herhangi bir soru sor, cevabın yanındaki / yanıttaki **trace_id**'yi göster.
- Yan ekrandaki canlı log'da **aynı trace_id**'nin aktığını göster:
```
[student.trace] ✅ [TRACE 9a25d3a9] status=ok path=deadline gates=PASS conf=high dur=87ms user=...
```
- **Anlat:** "Her istek izlenebilir — bir şey ters giderse trace_id ile loglardan
  birebir takip ederiz. Sistem kendini denetliyor."

---

## 3. "Hata olursa" güvenlik ağı (cebinde dursun)

Demoda bir şey çökerse panik yok — çirkin 500 yerine kullanıcı şunu görür:
> "Üzgünüm, beklenmedik bir sorun oluştu. Takip numarası: `<trace_id>`"

Sonra loglardan göster:
```bash
# Belirli isteği bul (yapısal):
docker exec cognitwin-api grep <trace_id> /app/data/student_trace.jsonl | python3 -m json.tool

# Canlı akış:
docker logs -f cognitwin-api | grep student.trace
```
Hata satırında `status=error`, hata mesajı ve **tam traceback** bulunur →
"sorunu anında lokalize ediyoruz" mesajı.

---

## 4. 30 saniyelik kapanış cümlesi

> "Özetle: mailden öğreniyor, gerçek deadline'larını önceliklendiriyor,
> öğretiyor, güvenli (uydurmuyor + PII maskeli + 10 kapı), ve her şey
> izlenebilir. Bir öğrencinin gününü gerçekten kolaylaştırıyor."

---

## Yedek tek-satır komutlar (curl)

```bash
B=http://localhost:8080/api/student/agent/chat
ask(){ curl -s $B -H 'Content-Type: application/json' -d "$1" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d["answer"]);print("— trace:",d.get("trace_id"),"| kaynak:",len(d.get("sources",[])))'; }

ask '{"message":"Fundamentals of Blockchain Presentations ne zaman","mode":"course_memory","user_id":"demo"}'
ask '{"message":"yaklaşan teslimlerim neler","mode":"course_memory","user_id":"demo"}'
ask '{"message":"bu hafta hangi sınavlarım var","mode":"course_memory","user_id":"demo"}'
ask '{"message":"recursion nedir","mode":"ask","user_id":"demo"}'
ask '{"message":"hocaya ödev uzatma maili yaz","mode":"email_draft","user_id":"demo"}'
```

## Sorun giderme
- **İlk cevap çok yavaş/donuyor** → ısınma isteğini atlamışsındır (Adım 0.3).
- **Her şey "bulamadım"** → konteyner eski kodda; `docker compose up -d cognitwin-api`.
- **Portal güncellenmiyor** → tarayıcıda hard-refresh (Cmd+Shift+R).
- **status'ta gates C9/C_STAB yok** → rebuild gerekiyor:
  `docker compose build cognitwin-api && docker compose up -d cognitwin-api`.
