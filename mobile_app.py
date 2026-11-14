"""
mobile_app.py - kirim hasil emosi ke aplikasi HP dan catat hasil live ke CSV
============================================================================
Dipakai oleh fusion_webcam.py lewat --web_url dan --log.

Aplikasi HP-nya milik proyek pendamping (Robot-Asistive-Socially-Sign-Language,
folder app-mobile). Backend-nya (Node, port 3001) sudah menyediakan:

    POST /api/emotion-result
    {"roomId": "demo-ta", "status": "detected",
     "emotions": ["happy"], "confidence": 0.92}

lalu meneruskannya lewat Socket.IO ke semua HP yang join room yang sama, dan
HP menampilkannya di panel wajah robot. Aturan validasinya ada di
app-mobile/shared/emotion.js (normalizeEmotion):

    status      detected | uncertain | no_face | waiting | paused | error
    emotions    1-2 nama dari EMOTIONS, HANYA untuk 'detected'
    confidence  0-1; untuk 'detected' wajib ada dan minimal 0.40

Payload yang melanggar aturan itu dibalas HTTP 400 dan tidak tampil di HP.
Hasil di HP kedaluwarsa sendiri 4 detik setelah pembaruan terakhir, jadi
pengirim di sini mengirim ulang paling lambat tiap 0.5 detik.

Video TIDAK dikirim - hanya label dan angka keyakinan.
"""

import csv
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from common import EMOTIONS

BASE_DIR = Path(__file__).resolve().parent
LIVE_DIR = BASE_DIR / "results" / "live"

# normalizeEmotion di app-mobile menolak 'detected' dengan confidence di bawah
# ini. Kebetulan sama dengan TAU_CONF bawaan fusion_webcam.py, tapi TAU_CONF
# bisa diturunkan lewat --tau_conf, jadi tetap dijaga di sini.
APP_MIN_CONF = 0.40

# Label sama dikirim ulang paling cepat tiap SEND_INTERVAL detik; label yang
# berubah langsung dikirim. HP menganggap hasil basi setelah 4 detik.
SEND_INTERVAL = 0.5

# Hasil yang tertahan lebih lama dari ini (backend lambat) dibuang, tidak
# dikirim - lebih baik HP menunggu hasil baru daripada menampilkan yang lama.
MAX_QUEUE_AGE = 1.5


# ===================================================================
# PEMETAAN HASIL FUSION -> PAYLOAD APLIKASI
# ===================================================================
def to_app_payload(result, face_found):
    """Ubah keluaran compound_emotion_decision() jadi payload /api/emotion-result.

    - Wajah tidak terdeteksi -> 'no_face'. Panel di HP adalah panel WAJAH, dan
      tanpa wajah p_visual cuma sisa frame terakhir, jadi labelnya tidak
      dikirim walaupun audio masih jalan.
    - TIDAK YAKIN -> 'uncertain' beserta keyakinannya.
    - TUNGGAL -> satu emosi. MAJEMUK -> dua emosi, urut dari yang terbesar.
    - confidence yang dikirim adalah p1, probabilitas fusion kelas teratas.
    """
    if not face_found:
        return {"status": "no_face"}
    p1 = min(max(float(result['p1']), 0.0), 1.0)
    if result['type'] == 'TIDAK YAKIN' or p1 < APP_MIN_CONF:
        return {"status": "uncertain", "confidence": round(p1, 4)}
    emotions = [EMOTIONS[int(result['c1'])]]
    if result['type'] == 'MAJEMUK':
        emotions.append(EMOTIONS[int(result['c2'])])
    return {"status": "detected", "emotions": emotions, "confidence": round(p1, 4)}


def _payload_key(payload):
    return payload["status"], tuple(payload.get("emotions", ()))


def default_log_path():
    return LIVE_DIR / ("live_%s.csv" % datetime.now().strftime("%Y%m%d_%H%M%S"))


# ===================================================================
# PENGIRIM KE BACKEND APLIKASI
# ===================================================================
class MobileAppClient:
    """Kirim hasil emosi ke backend app-mobile di thread terpisah.

    Loop utama cukup memanggil submit() tiap frame; HTTP tidak pernah
    menghambat loop kamera. Yang disimpan hanya SATU hasil terbaru, jadi kalau
    backend lambat, hasil lama tertimpa dan tidak menumpuk.

    Kalau send_log diisi, tiap pengiriman dicatat ke CSV (status HTTP dan
    waktu bolak-balik) - berguna sebagai data latensi aplikasi.
    """

    def __init__(self, url, room_id="demo-ta", api_key="", timeout=1.5, send_log=None):
        parsed = urlparse(url or "")
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("--web_url harus URL http/https backend aplikasi, "
                             "contoh http://localhost:3001")
        self.url = url.rstrip("/")
        self.room_id = (room_id or "").strip() or "demo-ta"
        self.api_key = api_key or ""
        self.timeout = timeout

        self._cond = threading.Condition()
        self._pending = None
        self._last_key = None
        self._last_queued = float("-inf")
        self._closed = False
        self._thread = None
        self._warned_at = float("-inf")

        self.sent = 0
        self.failed = 0
        self.rejected = 0          # HTTP 400/401: payload atau API key salah
        self.rtt_total_ms = 0.0
        self.last_ok = None        # None = belum pernah kirim

        self._send_file = None
        self._send_csv = None
        self._t0 = time.monotonic()
        if send_log is not None:
            send_log = Path(send_log)
            send_log.parent.mkdir(parents=True, exist_ok=True)
            self._send_file = send_log.open("w", newline="", encoding="utf-8")
            self._send_csv = csv.writer(self._send_file)
            self._send_csv.writerow(["waktu", "t_detik", "status", "emotions",
                                     "confidence", "http", "rtt_ms", "error"])

    # ---------- dipanggil dari loop utama ----------
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, payload):
        now = time.monotonic()
        key = _payload_key(payload)
        with self._cond:
            if self._closed:
                return
            if key == self._last_key and now - self._last_queued < SEND_INTERVAL:
                return
            self._last_key = key
            self._last_queued = now
            self._pending = (payload, now)
            self._cond.notify()

    def status_text(self):
        """Teks pendek untuk overlay layar."""
        if self.last_ok is None:
            state = "menyambung"
        elif self.last_ok:
            state = "ok"
        else:
            state = "GAGAL"
        return "app:%s %s" % (self.room_id, state)

    def summary(self):
        avg = self.rtt_total_ms / self.sent if self.sent else 0.0
        return ("[app] terkirim %d, gagal %d, ditolak %d, rata-rata bolak-balik %.1f ms"
                % (self.sent, self.failed, self.rejected, avg))

    # ---------- thread pengirim ----------
    def _post(self, payload):
        body = dict(payload, roomId=self.room_id)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-model-api-key"] = self.api_key
        req = Request(self.url + "/api/emotion-result",
                      data=json.dumps(body).encode("utf-8"),
                      headers=headers, method="POST")
        t = time.perf_counter()
        code, err = None, ""
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                resp.read(4096)
                code = resp.status
        except HTTPError as e:
            code = e.code
            try:
                err = e.read(300).decode("utf-8", "replace")
            except Exception:
                err = str(e)
        except Exception as e:
            err = "%s: %s" % (type(e).__name__, e)
        return code, (time.perf_counter() - t) * 1000.0, err

    def _record(self, payload, code, rtt_ms, err):
        ok = code is not None and 200 <= code < 300
        self.last_ok = ok
        if ok:
            self.sent += 1
            self.rtt_total_ms += rtt_ms
        elif code in (400, 401):
            self.rejected += 1
        else:
            self.failed += 1

        if not ok:
            now = time.monotonic()
            if now - self._warned_at >= 10:
                self._warned_at = now
                if code == 401:
                    print("[app] Ditolak 401: API key salah. Samakan --web_api_key / "
                          "MODEL_API_KEY dengan backend.")
                elif code == 400:
                    print("[app] Ditolak 400: payload tidak valid (%s). Payload: %s"
                          % (err.strip(), payload))
                else:
                    print("[app] Pengiriman ke %s gagal (%s). Backend app-mobile sudah "
                          "jalan? (npm.cmd run server)" % (self.url, err or code))

        if self._send_csv is not None:
            self._send_csv.writerow([
                datetime.now().isoformat(timespec="milliseconds"),
                "%.3f" % (time.monotonic() - self._t0),
                payload.get("status"),
                "+".join(payload.get("emotions", [])),
                payload.get("confidence", ""),
                code if code is not None else "",
                "%.1f" % rtt_ms,
                err[:200],
            ])
            self._send_file.flush()

    def _run(self):
        while True:
            with self._cond:
                while not self._closed and self._pending is None:
                    self._cond.wait()
                if self._closed:
                    return
                payload, queued_at = self._pending
                self._pending = None
            if time.monotonic() - queued_at > MAX_QUEUE_AGE:
                continue
            code, rtt_ms, err = self._post(payload)
            self._record(payload, code, rtt_ms, err)

    def close(self, final_status="paused"):
        """Hentikan thread, lalu kirim satu status penutup supaya panel di HP
        langsung kosong, tidak menunggu kedaluwarsa 4 detik."""
        with self._cond:
            self._closed = True
            self._pending = None
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=self.timeout + 0.5)
        if final_status and self.last_ok is not None:
            payload = {"status": final_status}
            code, rtt_ms, err = self._post(payload)
            self._record(payload, code, rtt_ms, err)
        if self._send_file is not None:
            self._send_file.close()


# ===================================================================
# PENCATAT HASIL LIVE
# ===================================================================
class LiveLogger:
    """Satu baris CSV per frame yang diproses, plus berkas .json berisi
    konfigurasi run (model, alpha, tau, sumber kamera) supaya angkanya bisa
    dilacak lagi saat menulis laporan.

    Kolom:
      waktu, t_detik     jam dinding dan detik sejak mulai
      wajah              1 kalau wajah terdeteksi di frame ini
      label, tipe        keputusan Persamaan 2.2 (TUNGGAL/MAJEMUK/TIDAK YAKIN)
      kelas1,p1,kelas2,p2,gap   dua kelas teratas hasil fusion
      status_app         status yang dikirim ke aplikasi HP
      alpha, tau         nilai saat itu (bisa diubah dengan tombol a/z/t/g)
      proses_ms          deteksi wajah + YOLO + fusion untuk frame ini
      fps                FPS loop saat itu
      vis_*, aud_*, fus_*   probabilitas tiap kelas per modalitas
    """

    def __init__(self, path, meta=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._file)
        self._csv.writerow(
            ["waktu", "t_detik", "wajah", "label", "tipe",
             "kelas1", "p1", "kelas2", "p2", "gap", "status_app",
             "alpha", "tau", "proses_ms", "fps"]
            + ["vis_" + e for e in EMOTIONS]
            + ["aud_" + e for e in EMOTIONS]
            + ["fus_" + e for e in EMOTIONS])
        self._t0 = time.monotonic()
        self.rows = 0
        if meta is not None:
            meta = dict(meta, mulai=datetime.now().isoformat(timespec="seconds"))
            with self.path.with_suffix(".json").open("w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

    def log(self, result, face_found, p_visual, p_audio, p_final,
            alpha, tau, proses_ms, fps, app_status):
        f4 = lambda v: "%.4f" % float(v)
        self._csv.writerow(
            [datetime.now().isoformat(timespec="milliseconds"),
             "%.3f" % (time.monotonic() - self._t0),
             1 if face_found else 0,
             result['label_id'], result['type'],
             EMOTIONS[int(result['c1'])], f4(result['p1']),
             EMOTIONS[int(result['c2'])], f4(result['p2']),
             f4(result['gap']), app_status,
             "%.2f" % alpha, "%.2f" % tau, "%.1f" % proses_ms, "%.1f" % fps]
            + [f4(v) for v in p_visual]
            + [f4(v) for v in p_audio]
            + [f4(v) for v in p_final])
        self.rows += 1
        if self.rows % 30 == 0:
            self._file.flush()

    def close(self):
        if not self._file.closed:
            self._file.close()
