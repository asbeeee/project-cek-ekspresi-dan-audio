"""
robot_gesture.py - kirim emosi yang stabil ke robot AiNex supaya kepalanya bergerak
==================================================================================
Dipakai oleh fusion_webcam.py lewat --gesture_url. Pasangannya di robot:
robot/ainex_emotion_gesture/scripts/emotion_gesture_node.py (port 8093).

Aturan kirim (satu gerakan per peragaan emosi):
  1. Kandidat per frame = emosi teratas hasil fusi, hanya bila wajah terdeteksi,
     keputusannya TUNGGAL atau MAJEMUK (bukan TIDAK YAKIN), keyakinannya
     >= min_conf, dan emosinya bukan Netral. Selain itu kandidat kosong.
  2. Kirim bila kandidat yang sama sudah bertahan hold_s detik (kedipan ke emosi
     lain yang lebih singkat dari 0,3 detik tidak memutus hitungan), muncul pada
     >= 70% frame selama hold_s detik terakhir, dan frame saat ini juga kandidat itu.
  3. Selama robot masih bergerak, tidak ada pengiriman baru.
  4. Emosi yang baru dikirim tidak dikirim lagi sampai emosi itu hilang selama
     rearm_s detik (peserta berganti ekspresi atau jeda). Jadi satu peragaan
     panjang tetap menghasilkan satu gerakan.
  5. Koneksi gagal: berhenti mengirim 30 detik. Robot melapor error: berhenti
     sampai program diulang (node robot juga perlu di-restart).

Yang dikirim hanya nama emosi dan angka keyakinan, bukan gambar atau suara.
Kalau pencatat pengujian aktif, tiap pengiriman dicatat ke *_kejadian.csv:
    gerak_kirim    emosi=happy p=0.82 id=...
    gerak_selesai  emosi=happy http=200 status=dry_run_done ms=1530 dur=1.500 id=...
                   (ms = bolak-balik HTTP termasuk lama gerakan, dur = lama gerakan menurut robot)
Tabel uji per subjek (pengujian/tabel_subjek.py) membaca kejadian ini.
"""

import json
import threading
import time
import uuid
from collections import deque
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from common import EMOTIONS, EMOTIONS_ID

GAGAL_JEDA_S = 30.0


def gesture_candidate(result, face_found, min_conf):
    """Emosi (nama Inggris) yang layak memicu gerakan pada frame ini, atau None."""
    if not face_found or not isinstance(result, dict):
        return None
    if result.get('type') not in ('TUNGGAL', 'MAJEMUK'):
        return None
    if float(result.get('p1', 0.0)) < min_conf:
        return None
    emo = EMOTIONS[int(result['c1'])]
    return None if emo == 'neutral' else emo


class RobotGestureClient:
    """Pengirim gerakan ke robot di thread terpisah; loop kamera tidak pernah menunggu robot."""

    def __init__(self, url, token, hold_s=1.5, min_conf=0.5, porsi=0.7, rearm_s=1.0,
                 timeout=20.0, session=None, gap_s=0.3):
        parsed = urlparse(url or "")
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("--gesture_url harus URL node gerakan robot, contoh http://192.168.50.10:8093")
        if not token or len(token) < 16:
            raise ValueError("Token robot kosong/pendek. Isi --gesture_token atau variabel "
                             "AINEX_RESPONSE_TOKEN (minimal 16 karakter, sama dengan di robot).")
        self.url = url.rstrip("/")
        self.token = token
        self.hold_s, self.min_conf, self.porsi = float(hold_s), float(min_conf), float(porsi)
        self.rearm_s, self.gap_s = float(rearm_s), float(gap_s)
        self.timeout = float(timeout)
        self.session = session

        self._hist = deque()                  # (waktu, kandidat)
        self._prev, self._prev_since = None, 0.0                      # kandidat frame sebelumnya
        self._streak, self._streak_start, self._streak_last = None, 0.0, float("-inf")
        self._blocked = {}                    # emosi -> waktu terakhir masih terlihat
        self._next_ok = 0.0
        self._gagal_sampai = float("-inf")
        self._now = 0.0
        self._busy = False
        self._job = None
        self._done = deque()                  # hasil dari thread, dicatat oleh thread utama
        self._cond = threading.Condition()
        self._closed = False
        self._thread = None
        self.disabled = False
        self.info = None                      # isi GET /status robot
        self.last = ""                        # teks status terakhir untuk layar

        self.sent = 0
        self.done_ok = 0
        self.rejected = 0
        self.failed = 0
        self.ms_total = 0.0

    # ---------- dipanggil dari loop utama ----------
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, result, face_found, now=None):
        """Panggil sekali per frame dengan hasil compound_emotion_decision()."""
        now = time.monotonic() if now is None else now
        self._now = now
        self._drain(now)
        cand = gesture_candidate(result, face_found, self.min_conf)
        if cand != self._prev:
            self._prev, self._prev_since = cand, now
        if cand is not None and cand == self._streak:
            self._streak_last = now
        elif now - self._streak_last > self.gap_s:      # emosi sebelumnya sudah hilang > 0,3 detik
            self._streak, self._streak_start, self._streak_last = cand, self._prev_since, now
        self._hist.append((now, cand))
        while self._hist and self._hist[0][0] < now - self.hold_s - 0.5:
            self._hist.popleft()
        if cand in self._blocked:
            self._blocked[cand] = now
        for emo, seen in list(self._blocked.items()):
            if now - seen >= self.rearm_s:
                self._blocked.pop(emo, None)

        if (cand is None or cand in self._blocked or self.disabled or self._closed
                or self._busy or now < self._next_ok):
            return None
        if cand != self._streak or now - self._streak_start < self.hold_s - 1e-6:   # belum stabil
            return None
        window = [c for t, c in self._hist if t >= now - self.hold_s]
        if sum(c == cand for c in window) < self.porsi * len(window):
            return None

        eid = uuid.uuid4().hex[:16]
        p1 = round(min(max(float(result['p1']), 0.0), 1.0), 4)
        with self._cond:
            self._busy = True
            self._job = dict(event_id=eid, emotion=cand, confidence=p1)
            self._cond.notify()
        self._blocked[cand] = now
        self.sent += 1
        self.last = "kirim %s" % EMOTIONS_ID[cand]
        self._event('gerak_kirim', 'emosi=%s p=%.2f id=%s' % (cand, p1, eid))
        return cand

    def status_text(self):
        """Teks pendek untuk overlay layar."""
        if self.disabled:
            return "robot: BERHENTI (error)"
        mode = ""
        if self.info is not None:
            mode = " dry-run" if self.info.get("dry_run") else " LIVE"
        if self._busy:
            return "robot%s: bergerak (%s)" % (mode, self.last.replace("kirim ", ""))
        if self._now < self._gagal_sampai:
            return "robot: GAGAL koneksi"
        return "robot%s: siap" % mode

    def summary(self):
        avg = self.ms_total / self.done_ok if self.done_ok else 0.0
        return ("[robot] gerakan dikirim %d, selesai %d, ditolak %d, gagal %d, rata-rata %.0f ms per gerakan"
                % (self.sent, self.done_ok, self.rejected, self.failed, avg))

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._drain(self._now)

    # ---------- internal ----------
    def _event(self, name, detail):
        if self.session is not None:
            self.session.event(name, detail)

    def _drain(self, now):
        """Olah hasil dari thread pengirim di thread utama: jeda berikutnya, hitungan, dan log.

        Semua waktu memakai jam yang sama dengan submit(), dan penulisan log tidak bertabrakan.
        """
        while self._done:
            job, code, status, ms, err, dur = self._done.popleft()
            if code == 200:
                self.done_ok += 1
                self.ms_total += ms
                self.last = "selesai %s" % EMOTIONS_ID[job['emotion']]
                self._next_ok = now + 0.5
            elif code == 409:                       # robot sibuk/jeda: gerakan belum terjadi, boleh dicoba lagi
                self.rejected += 1
                self._blocked.pop(job['emotion'], None)
                self._next_ok = now + 1.0
            elif code in (500, 503):
                self.failed += 1
                self.disabled = True
                print("[robot] Robot melaporkan error (%s). Pengiriman gerakan dihentikan. "
                      "Periksa terminal robot, lalu restart node gerakan." % status)
            elif code is None:
                self.failed += 1
                self._next_ok = self._gagal_sampai = now + GAGAL_JEDA_S
                print("[robot] Gagal menghubungi %s (%s). Jeda %.0f detik, tidak diulang."
                      % (self.url, err, GAGAL_JEDA_S))
            else:                                   # 400/401/403/422
                self.rejected += 1
                self._next_ok = now + 0.5
                print("[robot] Gerakan %s ditolak robot: HTTP %s %s" % (job['emotion'], code, status))
            name = 'gerak_selesai' if code == 200 else 'gerak_gagal'
            detail = 'emosi=%s http=%s status=%s ms=%.0f %sid=%s' % (
                job['emotion'], code if code is not None else '-', status, ms,
                'dur=%.3f ' % dur if dur is not None else '', job['event_id'])
            if err:
                detail += ' error=%s' % err[:80].replace(',', ';')
            self._event(name, detail)

    def _request(self, method, path, body=None, timeout=None):
        headers = {"Authorization": "Bearer " + self.token}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(self.url + path, data=data, headers=headers, method=method)
        t = time.perf_counter()
        code, payload, err = None, {}, ""
        try:
            with urlopen(req, timeout=timeout or self.timeout) as resp:
                code = resp.status
                payload = json.loads(resp.read(4096) or b"{}")
        except HTTPError as e:
            code = e.code
            try:
                payload = json.loads(e.read(1024) or b"{}")
            except Exception:
                payload = {}
        except Exception as e:
            err = "%s: %s" % (type(e).__name__, e)
        return code, payload, (time.perf_counter() - t) * 1000.0, err

    def _check(self):
        code, payload, _, err = self._request("GET", "/status", timeout=3.0)
        if code == 200:
            self.info = payload
            print("[robot] Tersambung ke %s: %s, emosi live %s, pan %s."
                  % (self.url, "DRY-RUN (robot tidak bergerak)" if payload.get("dry_run") else "LIVE",
                     payload.get("emosi_live"), "aktif" if payload.get("pan_aktif") else "tidak aktif"))
        elif code == 401:
            print("[robot] Ditolak 401: token tidak sama dengan AINEX_RESPONSE_TOKEN di robot.")
        else:
            print("[robot] Node gerakan belum menjawab di %s (%s). Sudah dijalankan di robot?"
                  % (self.url, err or code))

    def _run(self):
        self._check()
        while True:
            with self._cond:
                while not self._closed and self._job is None:
                    self._cond.wait()
                if self._closed:
                    return
                job = self._job
                self._job = None
            code, payload, ms, err = self._request("POST", "/gesture", job)
            status = payload.get("status", "") if isinstance(payload, dict) else ""
            dur = payload.get("duration_s") if isinstance(payload, dict) else None
            dur = float(dur) if isinstance(dur, (int, float)) else None
            self._done.append((job, code, status, ms, err, dur))    # diolah _drain() di thread utama
            self._busy = False
