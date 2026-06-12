#!/usr/bin/env bash
# Öğrenci ajanı demo yardımcısı — UI olmadan, tek komutla.
#
# Kullanım:
#   bash scripts/demo.sh                      # tüm demo sorularını sırayla çalıştırır
#   bash scripts/demo.sh "soru" [mod]         # tek soru sorar (mod: ask|course_memory|email_draft|exam_prep)
#   bash scripts/demo.sh logs                 # canlı trace loglarını izler
#
# Port otomatik seçilir: önce portal (8080), o yoksa API'ye doğrudan (8600).

set -u

pick_port() {
  for p in 8080 8600; do
    if curl -s -m 3 -o /dev/null "http://localhost:$p/health" 2>/dev/null; then
      echo "$p"; return 0
    fi
  done
  echo ""; return 1
}

PORT="$(pick_port)"
if [ -z "$PORT" ]; then
  echo "❌ Backend erişilemiyor (8080 ve 8600 kapalı). Çalıştır: docker compose up -d cognitwin-api"
  exit 1
fi
BASE="http://localhost:$PORT/api/student/agent/chat"

# Canlı log modu
if [ "${1:-}" = "logs" ]; then
  echo "📜 Canlı trace logları (Ctrl+C ile çık)…"
  docker logs -f cognitwin-api 2>&1 | grep --line-buffered "student.trace"
  exit 0
fi

ask() {
  local msg="$1" mode="${2:-ask}"
  echo "──────────────────────────────────────────────"
  echo "❓ [$mode] $msg"
  MSG="$msg" MODE="$mode" BASE="$BASE" python3 - <<'PY'
import os, json, urllib.request
body = json.dumps({"message": os.environ["MSG"], "mode": os.environ["MODE"], "user_id": "demo"}).encode()
req = urllib.request.Request(os.environ["BASE"], data=body, headers={"Content-Type": "application/json"})
try:
    d = json.load(urllib.request.urlopen(req, timeout=150))
except Exception as e:
    print("❌ HATA:", e); raise SystemExit(0)
print("\n" + (d.get("answer") or "").strip())
print("\n— trace_id:", d.get("trace_id"),
      "| kaynak:", len(d.get("sources", [])),
      "| güven:", (d.get("gate_report") or {}).get("overall_confidence"))
PY
  echo
}

# Tek soru modu
if [ -n "${1:-}" ]; then
  ask "$1" "${2:-ask}"
  exit 0
fi

# Tüm demo akışı
echo "🔌 Port: $PORT"
echo "🔥 Isınma isteği (ilk istek yavaş olabilir)…"
ask "merhaba" ask >/dev/null 2>&1 || true

ask "Fundamentals of Blockchain Presentations ne zaman" course_memory
ask "yaklaşan teslimlerim neler" course_memory
ask "bu hafta hangi sınavlarım var" course_memory
ask "recursion nedir" ask
ask "hocaya ödev uzatma maili yaz" email_draft
ask "ZZZ999 dersinin notu kaç" course_memory

echo "✅ Demo akışı bitti. Belirli bir isteği loglardan görmek için:"
echo "   docker exec cognitwin-api grep <trace_id> /app/data/student_trace.jsonl | python3 -m json.tool"
