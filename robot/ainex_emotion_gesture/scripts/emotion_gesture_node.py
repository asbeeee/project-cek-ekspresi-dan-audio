#!/usr/bin/env python3
"""
emotion_gesture_node.py - gerakan kepala AiNex sesuai emosi (ROS Noetic, Python 3.8)
Tugas Akhir - Hasbi Huda Maulaya (140910220045)

Laptop (fusion_webcam.py --gesture_url) mengirim emosi yang sudah stabil lewat
HTTP di LAN. Node ini menjalankan SATU gerakan kepala untuk emosi itu lewat
topic HeadState. Enam emosi punya gerakan; Netral tidak.

    POST /gesture   {"event_id": "...", "emotion": "happy", "confidence": 0.82}
    GET  /status    keadaan node (dry-run, sibuk, emosi yang boleh live)

Keduanya wajib header  Authorization: Bearer <AINEX_RESPONSE_TOKEN>.

Pola keamanannya mengikuti response_node.py milik proyek pendamping
(Robot-Asistive-Socially-Sign-Language/robot/ainex_sign_response):
  - bawaan dry-run: tidak membuka driver servo, robot tidak bergerak
  - live hanya bila perangkat_sudah_dicek: true dan emosinya ada di emosi_live
  - satu gerakan dalam satu waktu; permintaan saat sibuk ditolak (409), tidak diantre
  - jeda antar gerakan, ID duplikat diabaikan
  - setelah satu error, node menolak semua gerakan sampai di-restart
  - tiap gerakan selalu kembali ke posisi tengah dan tidak keluar dari batas
    posisi yang sudah diuji (config/gestures.yaml)

Menjalankan (SSH robot, terminal yang ROS-nya aktif):
    export AINEX_RESPONSE_TOKEN='token-acak-minimal-16-karakter'
    python3 /home/ubuntu/ainex_emotion_gesture/scripts/emotion_gesture_node.py
    python3 .../emotion_gesture_node.py _dry_run:=false        # setelah kalibrasi
"""
import hmac
import json
import math
import os
from pathlib import Path
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rospy
from std_msgs.msg import String
import yaml

EMOSI_BERGERAK = ("angry", "disgust", "fear", "happy", "sad", "surprise")   # netral tidak bergerak
# Lewat pulsa servo hanya lengan (ID 13-22). Kaki (1-12) tidak pernah disentuh supaya keseimbangan
# robot tidak berubah; kepala (23-24) tetap lewat topic HeadState dengan batas yang sudah diuji.
ID_BOLEH = range(13, 23)
NAMA_AMAN = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
MAKS_LANGKAH = 16
MAKS_DURASI_S = 8.0


def lama_aksi(path):
    """Lama action group bawaan (berkas .d6a, SQLite) dalam detik, dari kolom Time tiap baris.

    None bila berkas tidak ada atau formatnya lain; node lalu menganggap run_action
    sudah menunggu sampai gerakan selesai.
    """
    try:
        import sqlite3
        con = sqlite3.connect("file:%s?mode=ro" % Path(path).resolve(), uri=True)
        try:
            baris = con.execute("SELECT * FROM ActionGroup").fetchall()
        finally:
            con.close()
        total = sum(float(b[1]) for b in baris) / 1000.0
        return total if total > 0 else None
    except Exception:
        return None


def _angka(x, nama):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("%s harus angka" % nama)
    return float(x)


def _sumbu(cfg, nama, maks_offset_batas, maks_kecepatan_batas):
    """Baca pengaturan satu sumbu kepala (tilt atau pan) dan periksa batasnya."""
    tengah = _angka(cfg["tengah"], nama + ".tengah")
    low = _angka(cfg["min"], nama + ".min")
    high = _angka(cfg["maks"], nama + ".maks")
    arah = cfg.get("arah", 1)
    maks_offset = _angka(cfg.get("maks_offset", maks_offset_batas), nama + ".maks_offset")
    kecepatan = _angka(cfg.get("maks_kecepatan", maks_kecepatan_batas), nama + ".maks_kecepatan")
    if not -1.0 <= low < high <= 1.0:
        raise ValueError("%s: batas min/maks tidak masuk akal" % nama)
    if not low <= tengah <= high:
        raise ValueError("%s: posisi tengah di luar batas min/maks" % nama)
    if arah not in (1, -1):
        raise ValueError("%s.arah harus 1 atau -1" % nama)
    if not 0 < maks_offset <= maks_offset_batas:
        raise ValueError("%s.maks_offset harus di antara 0 dan %.2f" % (nama, maks_offset_batas))
    if not 0 < kecepatan <= maks_kecepatan_batas:
        raise ValueError("%s.maks_kecepatan harus di antara 0 dan %.2f" % (nama, maks_kecepatan_batas))
    topic = cfg.get("topic", "")
    if not isinstance(topic, str) or not topic.startswith("/"):
        raise ValueError("%s.topic tidak valid" % nama)
    return dict(tengah=tengah, min=low, maks=high, arah=arah, maks_offset=maks_offset,
                kecepatan=kecepatan, topic=topic)


def baca_servo(config):
    """Bagian 'servo' di gestures.yaml: nomor ID, posisi awal, dan batas tiap sendi (satuan pulsa 0-1000)."""
    s = config.get("servo")
    if not s:
        return None
    ids, awal, batas = s.get("id") or {}, s.get("posisi_awal") or {}, s.get("batas") or {}
    if not ids:
        raise ValueError("servo.id kosong")
    for n, i in ids.items():
        if type(i) is not int or i not in ID_BOLEH:
            raise ValueError("servo.id.%s harus 13-22 (hanya lengan; kaki dan kepala tidak lewat sini)" % n)
        if n not in awal or n not in batas:
            raise ValueError("servo.%s perlu posisi_awal dan batas" % n)
        b = batas[n]
        if (not isinstance(b, list) or len(b) != 2 or any(type(x) is not int for x in b)
                or not 0 <= b[0] < b[1] <= 1000):
            raise ValueError("servo.batas.%s harus [min, maks] di 0-1000" % n)
        if type(awal[n]) is not int or not b[0] <= awal[n] <= b[1]:
            raise ValueError("servo.posisi_awal.%s di luar batas" % n)
    if len(set(ids.values())) != len(ids):
        raise ValueError("servo.id ada yang dobel")
    kec = _angka(s.get("maks_kecepatan", 800), "servo.maks_kecepatan")
    skala = _angka(s.get("skala", 1.0), "servo.skala")
    if not 0 < kec <= 1500:
        raise ValueError("servo.maks_kecepatan harus 0-1500 pulsa per detik")
    if not 0 < skala <= 1:
        raise ValueError("servo.skala harus di antara 0 dan 1")
    return dict(id=dict(ids), awal=dict(awal), batas=dict(batas), kecepatan=kec, skala=skala)


def susun_pose(emosi, langkah, servo, tilt):
    """Langkah 'pose' -> [('pose', durasi, [[id, pulsa], ...], tilt_atau_None) | ('tahan', detik)].

    Tiap langkah: {t: detik, sendi: {nama_sendi: pulsa}, turun: offset_kepala}. 'sendi' (lengan, pulsa
    servo) dan 'turun' (kepala, sama seperti langkah biasa) boleh salah satu atau keduanya. Yang tidak
    ditulis tetap di posisi sebelumnya; langkah pertama berangkat dari posisi_awal dan kepala tengah.
    Langkah terakhir wajib mengembalikan lengan ke posisi_awal dan kepala ke turun: 0.
    'skala' memperkecil gerakan lengan: posisi = awal + skala*(target - awal).
    """
    if servo is None:
        raise ValueError("gerakan.%s memakai pose; isi bagian 'servo' di gestures.yaml" % emosi)
    awal, k = servo["awal"], servo["skala"]
    kini, turun = dict(awal), 0.0
    urutan, total = [], 0.0
    for i, st in enumerate(langkah):
        nama = "gerakan.%s pose %d" % (emosi, i + 1)
        if not isinstance(st, dict):
            raise ValueError(nama + " harus berupa pengaturan")
        if "tahan" in st:
            d = _angka(st["tahan"], nama)
            if set(st) != {"tahan"} or not 0 < d <= 3.0:
                raise ValueError(nama + ": tahan harus 0-3 detik dan berdiri sendiri")
            urutan.append(("tahan", d))
            total += d
            continue
        if "t" not in st or not set(st) <= {"t", "sendi", "turun"} or len(st) < 2:
            raise ValueError(nama + ": langkah pose perlu 't' dan 'sendi' dan/atau 'turun'")
        d = _angka(st["t"], nama + " t")
        if not 0.2 <= d <= 3.0:
            raise ValueError(nama + ": t harus 0,2-3,0 detik")
        baru = dict(kini)
        sendi = st.get("sendi") or {}
        if not isinstance(sendi, dict):
            raise ValueError(nama + ": 'sendi' harus berupa pengaturan")
        for n, v in sendi.items():
            if n not in servo["id"]:
                raise ValueError(nama + ": sendi '%s' tidak ada di servo.id" % n)
            lo, hi = servo["batas"][n]
            if type(v) is not int or not lo <= v <= hi:
                raise ValueError(nama + ": %s=%s di luar batas %s-%s" % (n, v, lo, hi))
            baru[n] = v
        nyata = {n: int(round(awal[n] + k * (baru[n] - awal[n]))) for n in baru}
        lama = {n: int(round(awal[n] + k * (kini[n] - awal[n]))) for n in kini}
        if max(abs(nyata[n] - lama[n]) for n in nyata) / d > servo["kecepatan"] + 1e-9:
            raise ValueError(nama + ": lengan terlalu cepat; perbesar t")
        p_tilt = None
        if "turun" in st:
            turun_lama, turun = turun, _angka(st["turun"], nama + " turun")
            if abs(turun) > tilt["maks_offset"] + 1e-9:
                raise ValueError(nama + ": offset turun melebihi maks_offset tilt")
            if abs(turun - turun_lama) / d > tilt["kecepatan"] + 1e-9:
                raise ValueError(nama + ": kepala terlalu cepat; perbesar t")
            p_tilt = tilt["tengah"] + tilt["arah"] * turun
            if not tilt["min"] - 1e-9 <= p_tilt <= tilt["maks"] + 1e-9:
                raise ValueError(nama + ": posisi tilt di luar batas yang sudah diuji")
            p_tilt = round(min(tilt["maks"], max(tilt["min"], p_tilt)), 4)
        posisi = [[servo["id"][n], nyata[n]] for n in sorted(nyata, key=servo["id"].get)] if sendi or i == 0 else None
        urutan.append(("pose", d, posisi, p_tilt))
        total += d
        kini = baru
    if any(kini[n] != awal[n] for n in awal):
        beda = ", ".join(n for n in awal if kini[n] != awal[n])
        raise ValueError("gerakan.%s harus diakhiri di posisi_awal (belum kembali: %s)" % (emosi, beda))
    if abs(turun) > 1e-9:
        raise ValueError("gerakan.%s harus diakhiri dengan kepala kembali (turun: 0)" % emosi)
    return urutan, total


def susun_gerakan(config):
    """Ubah bagian 'gerakan' di gestures.yaml menjadi urutan perintah yang siap dikirim.

    Hasil: {emosi: dict(nama, aksi, langkah=[('gerak', durasi, tilt, pan) | ('tahan', detik)], durasi)}
    tilt dan pan berupa posisi mutlak HeadState; pan None bila pan tidak aktif.
    Setiap langkah 'gerak' memakai offset dari posisi tengah:
        turun  positif = kepala menunduk, negatif = mendongak
        kanan  positif = menoleh ke satu sisi, negatif = sisi lain
    Offset yang tidak ditulis sama dengan langkah sebelumnya. Perubahan offset dibagi
    t tidak boleh melebihi maks_kecepatan sumbunya (satuan posisi per detik).
    """
    # Batas keras: kepala paling jauh 0,6 rad (~34°) dari tengah dan 1,5 rad/detik.
    tilt = _sumbu(config["tilt"], "tilt", 0.60, 1.5)
    pan_cfg = config.get("pan") or {}
    pan = _sumbu(pan_cfg, "pan", 0.40, 1.0) if pan_cfg.get("aktif") is True else None
    servo = baca_servo(config)
    hasil = {}
    for emosi, g in (config.get("gerakan") or {}).items():
        if emosi not in EMOSI_BERGERAK:
            raise ValueError("Emosi '%s' tidak dikenal atau tidak boleh punya gerakan" % emosi)
        if not isinstance(g, dict):
            raise ValueError("gerakan.%s harus berupa pengaturan" % emosi)
        aksi = g.get("aksi")
        if aksi is not None and (not isinstance(aksi, str) or not aksi or not set(aksi) <= NAMA_AMAN):
            raise ValueError("gerakan.%s.aksi tidak valid" % emosi)
        nama_gerak = str(g.get("nama", emosi))
        if "pose" in g:
            # Lengan dan kepala lewat pulsa servo dalam SATU jalur (MotionManager). Tidak dicampur
            # dengan topic HeadState supaya dua proses tidak menulis ke bus servo bersamaan.
            if g.get("langkah") or g.get("langkah_tanpa_pan") or aksi:
                raise ValueError("gerakan.%s: pakai 'pose' saja, jangan dicampur langkah/aksi" % emosi)
            pose = g["pose"] or []
            if not pose or len(pose) > MAKS_LANGKAH:
                raise ValueError("gerakan.%s: pose kosong atau terlalu banyak langkah" % emosi)
            urutan, total = susun_pose(emosi, pose, servo, tilt)
            if total > MAKS_DURASI_S:
                raise ValueError("gerakan.%s lebih dari %.0f detik" % (emosi, MAKS_DURASI_S))
            if servo["skala"] < 1:
                nama_gerak += " (skala %.0f%%)" % (100 * servo["skala"])
            hasil[emosi] = dict(nama=nama_gerak, aksi=None, langkah=[], pose=urutan, durasi=total)
            continue
        langkah = g.get("langkah") or []
        pakai_pan = any(isinstance(s, dict) and "kanan" in s for s in langkah)
        if pakai_pan and pan is None:
            if "langkah_tanpa_pan" not in g:
                raise ValueError("gerakan.%s memakai pan; isi langkah_tanpa_pan atau aktifkan pan" % emosi)
            langkah = g["langkah_tanpa_pan"] or []
            nama_gerak += " (versi tanpa pan)"
        if not langkah and aksi is None:
            raise ValueError("gerakan.%s kosong" % emosi)
        if len(langkah) > MAKS_LANGKAH:
            raise ValueError("gerakan.%s terlalu banyak langkah" % emosi)
        turun, kanan, total, urutan = 0.0, 0.0, 0.0, []
        for i, s in enumerate(langkah):
            nama = "gerakan.%s langkah %d" % (emosi, i + 1)
            if not isinstance(s, dict):
                raise ValueError(nama + " harus berupa pengaturan")
            if "tahan" in s:
                if set(s) != {"tahan"}:
                    raise ValueError(nama + ": langkah tahan hanya berisi 'tahan'")
                d = _angka(s["tahan"], nama)
                if not 0 < d <= 3.0:
                    raise ValueError(nama + ": tahan harus 0-3 detik")
                urutan.append(("tahan", d))
                total += d
                continue
            if not set(s) <= {"t", "turun", "kanan"} or "t" not in s:
                raise ValueError(nama + ": langkah gerak perlu 't' dan boleh berisi 'turun'/'kanan'")
            d = _angka(s["t"], nama + " t")
            if not 0.15 <= d <= 2.0:
                raise ValueError(nama + ": t harus 0,15-2,0 detik")
            turun_lama, kanan_lama = turun, kanan
            turun = _angka(s.get("turun", turun), nama + " turun")
            kanan = _angka(s.get("kanan", kanan), nama + " kanan")
            # gerakan pertama dianggap berangkat dari posisi tengah
            if abs(turun - turun_lama) / d > tilt["kecepatan"] + 1e-9:
                raise ValueError(nama + ": tilt terlalu cepat; perbesar t")
            if pan is not None and abs(kanan - kanan_lama) / d > pan["kecepatan"] + 1e-9:
                raise ValueError(nama + ": pan terlalu cepat; perbesar t")
            if pan is None and kanan != 0:
                raise ValueError(nama + ": pan tidak aktif, 'kanan' harus 0")
            if abs(turun) > tilt["maks_offset"] + 1e-9:
                raise ValueError(nama + ": offset turun melebihi maks_offset tilt")
            p_tilt = tilt["tengah"] + tilt["arah"] * turun
            if not tilt["min"] - 1e-9 <= p_tilt <= tilt["maks"] + 1e-9:
                raise ValueError(nama + ": posisi tilt di luar batas yang sudah diuji")
            p_pan = None
            if pan is not None:
                if abs(kanan) > pan["maks_offset"] + 1e-9:
                    raise ValueError(nama + ": offset kanan melebihi maks_offset pan")
                p_pan = pan["tengah"] + pan["arah"] * kanan
                if not pan["min"] - 1e-9 <= p_pan <= pan["maks"] + 1e-9:
                    raise ValueError(nama + ": posisi pan di luar batas yang sudah diuji")
                p_pan = round(min(pan["maks"], max(pan["min"], p_pan)), 4)
            urutan.append(("gerak", d, round(min(tilt["maks"], max(tilt["min"], p_tilt)), 4), p_pan))
            total += d
        if urutan and (abs(turun) > 1e-9 or abs(kanan) > 1e-9):
            raise ValueError("gerakan.%s harus diakhiri kembali ke tengah (turun: 0, kanan: 0)" % emosi)
        if total > MAKS_DURASI_S:
            raise ValueError("gerakan.%s lebih dari %.0f detik" % (emosi, MAKS_DURASI_S))
        hasil[emosi] = dict(nama=nama_gerak, aksi=aksi, langkah=urutan, pose=[], durasi=total)
    if not hasil:
        raise ValueError("Belum ada gerakan di gestures.yaml")
    return hasil, tilt, pan, servo


class Penggerak:
    def __init__(self, config, dry_run):
        self.config = config
        self.dry_run = dry_run
        self.gerakan, self.tilt, self.pan, self.servo = susun_gerakan(config)
        folder_aksi = Path(config.get("folder_aksi", ""))
        for emosi, g in self.gerakan.items():
            g["durasi_aksi"] = 0.0
            if g["aksi"]:
                d = lama_aksi(folder_aksi / (g["aksi"] + ".d6a"))
                if d:
                    g["durasi_aksi"] = d
                    g["durasi"] += d
                    rospy.loginfo("Aksi %s untuk %s: %.1f detik", g["aksi"], emosi, d)
                    if g["durasi"] > 10:
                        rospy.logwarn("Aksi %s lebih dari 10 detik; laptop bisa menganggapnya gagal", g["aksi"])
        live = config.get("emosi_live", [])
        if not isinstance(live, list) or any(e not in self.gerakan for e in live):
            raise ValueError("emosi_live hanya boleh berisi emosi yang punya gerakan")
        self.emosi_live = list(live)
        self.min_keyakinan = _angka(config.get("min_keyakinan", 0.5), "min_keyakinan")
        self.jeda = _angka(config.get("jeda_s", 1.0), "jeda_s")
        if not (0 <= self.min_keyakinan <= 1 and 0 <= self.jeda <= 30):
            raise ValueError("min_keyakinan harus 0-1 dan jeda_s 0-30")
        self.manager = None
        self.pub = {}
        self.msg = None
        if not dry_run:
            if config.get("perangkat_sudah_dicek") is not True:
                raise ValueError("Kalibrasi kepala dulu (README_GERAK.md langkah 3), "
                                 "lalu isi perangkat_sudah_dicek: true")
            if not self.emosi_live:
                raise ValueError("emosi_live kosong; isi emosi yang sudah dites gerakannya")
            from ainex_interfaces.msg import HeadState
            self.msg = HeadState
            self.pub["tilt"] = rospy.Publisher(self.tilt["topic"], HeadState, queue_size=1)
            if self.pan is not None:
                self.pub["pan"] = rospy.Publisher(self.pan["topic"], HeadState, queue_size=1)
            aksi = [self.gerakan[e]["aksi"] for e in self.emosi_live if self.gerakan[e]["aksi"]]
            pakai_pose = any(self.gerakan[e]["pose"] for e in self.emosi_live)
            if aksi or pakai_pose:
                folder = Path(config.get("folder_aksi", ""))
                for a in aksi:
                    if not (folder / (a + ".d6a")).is_file():
                        raise ValueError("Aksi %s.d6a tidak ada di %s" % (a, folder))
                from ainex_kinematics.motion_manager import MotionManager
                self.manager = MotionManager(str(folder))
                if not all(callable(getattr(self.manager, f, None)) for f in ("run_action", "set_servos_position")):
                    raise ValueError("API MotionManager tidak sesuai")
        self.lock = threading.Lock()
        self.seen = OrderedDict()
        self.until = 0.0
        self.faulted = False
        self.terakhir = None
        self.status_pub = rospy.Publisher("~status", String, queue_size=10, latch=True)

    # ------------------------------------------------------------------
    def lapor(self, event, status):
        data = dict(event, status=status, dry_run=self.dry_run)
        self.terakhir = data
        self.status_pub.publish(String(data=json.dumps(data)))
        rospy.loginfo("%s", json.dumps(data))

    def keadaan(self):
        return dict(status="ok", dry_run=self.dry_run, sibuk=self.lock.locked(), rusak=self.faulted,
                    pan_aktif=self.pan is not None, emosi_live=self.emosi_live,
                    skala_lengan=self.servo["skala"] if self.servo else None,
                    emosi=sorted(self.gerakan), terakhir=self.terakhir)

    def _tunggu_subscriber(self, pub):
        batas = time.monotonic() + 3.0
        while pub.get_num_connections() == 0:
            if rospy.is_shutdown() or time.monotonic() >= batas:
                raise RuntimeError("Pengendali kepala tidak mendengarkan topic %s" % pub.resolved_name)
            time.sleep(0.05)

    def _jalankan(self, g):
        if self.dry_run:
            rospy.loginfo("DRY RUN %s: aksi=%s langkah=%s pose=%s", g["nama"], g["aksi"], g["langkah"], g["pose"])
            time.sleep(g["durasi"])            # supaya alur laptop sama dengan saat live
            return
        if g["pose"]:
            if any(s[0] == "pose" and s[3] is not None for s in g["pose"]):
                self._tunggu_subscriber(self.pub["tilt"])
            for s in g["pose"]:
                if rospy.is_shutdown():
                    raise RuntimeError("ROS berhenti di tengah gerakan")
                if s[0] == "tahan":
                    time.sleep(s[1])
                    continue
                _, d, posisi, p_tilt = s
                jeda = 0.0
                if p_tilt is not None:
                    # Kepala ditulis ke bus servo oleh ainex_controller; beri jeda singkat sebelum
                    # node ini menulis perintah lengan supaya dua paket tidak bertabrakan di bus.
                    self.pub["tilt"].publish(self.msg(position=p_tilt, duration=d))
                    jeda = 0.05
                    time.sleep(jeda)
                if posisi:
                    self.manager.set_servos_position(int(d * 1000), posisi)
                time.sleep(max(d - jeda, 0) + 0.05)
            return
        if g["aksi"]:
            t0 = time.monotonic()
            self.manager.run_action(g["aksi"])
            sisa = g["durasi_aksi"] - (time.monotonic() - t0)
            if sisa > 0:            # run_action tidak menunggu: tahan sampai action selesai
                time.sleep(sisa)
        if not g["langkah"]:
            return
        dipakai = ["tilt"] + (["pan"] if self.pan is not None else [])
        for k in dipakai:
            self._tunggu_subscriber(self.pub[k])
        for s in g["langkah"]:
            if rospy.is_shutdown():
                raise RuntimeError("ROS berhenti di tengah gerakan")
            if s[0] == "tahan":
                time.sleep(s[1])
                continue
            _, d, p_tilt, p_pan = s
            for k in dipakai:
                if self.pub[k].get_num_connections() == 0:
                    raise RuntimeError("Pengendali kepala terputus (%s)" % k)
            self.pub["tilt"].publish(self.msg(position=p_tilt, duration=d))
            if p_pan is not None:
                self.pub["pan"].publish(self.msg(position=p_pan, duration=d))
            time.sleep(d + 0.05)

    def gerak(self, event):
        event_id = event.get("event_id")
        emosi = event.get("emotion")
        conf = event.get("confidence")
        if (not isinstance(event_id, str) or not 1 <= len(event_id) <= 80
                or not isinstance(emosi, str)
                or type(conf) not in (int, float) or not math.isfinite(conf) or not 0 <= conf <= 1):
            return 400, {"status": "invalid_request"}
        if emosi == "neutral":
            return 422, {"status": "neutral_no_gesture"}
        if emosi not in self.gerakan:
            return 400, {"status": "unknown_emotion"}
        if conf < self.min_keyakinan:
            return 422, {"status": "low_confidence"}
        if not self.dry_run and emosi not in self.emosi_live:
            return 403, {"status": "emotion_not_enabled_for_live_motion"}
        if not self.lock.acquire(blocking=False):
            return 409, {"status": "busy"}
        try:
            if self.faulted or rospy.is_shutdown():
                return 503, {"status": "disabled_after_fault_or_shutdown"}
            if event_id in self.seen:
                return 200, {"status": "duplicate_ignored"}
            if time.monotonic() < self.until:
                return 409, {"status": "cooldown"}
            self.seen[event_id] = True
            if len(self.seen) > 256:
                self.seen.popitem(last=False)
            ev = dict(event_id=event_id, emotion=emosi, confidence=round(float(conf), 4))
            self.lapor(ev, "started")
            g = self.gerakan[emosi]
            t0 = time.monotonic()
            try:
                self._jalankan(g)
                status = "dry_run_done" if self.dry_run else "command_sequence_done"
                self.lapor(ev, status)
                return 200, {"status": status, "gesture": g["nama"],
                             "duration_s": round(time.monotonic() - t0, 3)}
            except Exception as error:
                self.faulted = True
                rospy.logerr("Gerakan gagal: %s", error)
                self.lapor(ev, "failed")
                return 500, {"status": "failed_restart_required"}
            finally:
                self.until = time.monotonic() + self.jeda
        finally:
            self.lock.release()


def buat_handler(penggerak, token):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def reply(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _boleh(self):
            if hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                return True
            self.reply(401, {"status": "unauthorized"})
            return False

        def do_GET(self):
            if self.path != "/status":
                self.reply(404, {"status": "not_found"})
            elif self._boleh():
                self.reply(200, penggerak.keadaan())

        def do_POST(self):
            if self.path != "/gesture":
                self.reply(404, {"status": "not_found"})
                return
            if not self._boleh():
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2048:
                    raise ValueError("Ukuran tidak valid")
                event = json.loads(self.rfile.read(size))
                if not isinstance(event, dict):
                    raise ValueError("Harus objek JSON")
            except (ValueError, UnicodeError):
                self.reply(400, {"status": "invalid_request"})
                return
            code, hasil = penggerak.gerak(event)
            self.reply(code, hasil)

        def log_message(self, *args):
            pass

    return Handler


def main():
    rospy.init_node("emotion_gesture")
    token = os.environ.get("AINEX_RESPONSE_TOKEN", "")
    if len(token) < 16:
        raise ValueError("Isi AINEX_RESPONSE_TOKEN (minimal 16 karakter)")
    bawaan = Path(__file__).resolve().parent.parent / "config/gestures.yaml"
    with open(rospy.get_param("~config", str(bawaan)), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    dry_run = rospy.get_param("~dry_run", True)
    if type(dry_run) is not bool:
        raise ValueError("dry_run harus true/false")
    penggerak = Penggerak(config, dry_run)
    server = ThreadingHTTPServer((rospy.get_param("~bind", "0.0.0.0"),
                                  int(rospy.get_param("~port", 8093))), buat_handler(penggerak, token))
    server.timeout = 0.5
    rospy.loginfo("Gerakan emosi siap di port %s, dry_run=%s, live=%s, pan=%s",
                  server.server_port, dry_run, penggerak.emosi_live, penggerak.pan is not None)
    try:
        while not rospy.is_shutdown():
            server.handle_request()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
