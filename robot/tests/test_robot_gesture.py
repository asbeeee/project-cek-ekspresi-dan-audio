"""Jalankan dari root repo:  python -m unittest discover -s robot/tests -v

Menguji robot_gesture.py (pengirim di laptop) terhadap node robot yang
dijalankan lokal dalam dry-run dengan ROS stub, lalu mensimulasikan satu sesi S9
lengkap dan memeriksa hasil hitung tabel_subjek.py. Tidak butuh robot,
kamera, maupun model.
"""
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pengujian'))
import robot_gesture as RG  # noqa: E402
from common import EMOTIONS  # noqa: E402

PKG = ROOT / 'robot/ainex_emotion_gesture'
spec = importlib.util.spec_from_file_location('emotion_gesture_node_uji', PKG / 'scripts/emotion_gesture_node.py')
node = importlib.util.module_from_spec(spec)
ros = MagicMock()
ros.is_shutdown.return_value = False
with patch.dict(sys.modules, {'rospy': ros, 'std_msgs': MagicMock(), 'std_msgs.msg': MagicMock()}):
    spec.loader.exec_module(node)

TOKEN = 'test-token-123456'


def hasil(emo, p1=0.8, jenis='TUNGGAL'):
    c1 = EMOTIONS.index(emo)
    return {'type': jenis, 'c1': c1, 'c2': (c1 + 1) % 7, 'p1': p1, 'p2': 0.1, 'gap': p1 - 0.1}


class Robot:
    """Node gerakan dry-run di 127.0.0.1 dengan waktu gerak dipercepat."""

    def __init__(self, jeda=0.0):
        cfg = yaml.safe_load((PKG / 'config/gestures.yaml').read_text(encoding='utf-8'))
        cfg['jeda_s'] = jeda
        self.p = node.Penggerak(copy.deepcopy(cfg), True)
        self.server = node.ThreadingHTTPServer(('127.0.0.1', 0), node.buat_handler(self.p, TOKEN))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = 'http://127.0.0.1:%d' % self.server.server_port

    def tutup(self):
        self.server.shutdown()
        self.server.server_close()


def tunggu_selesai(c, batas=3.0):
    akhir = time.monotonic() + batas
    while c._busy and time.monotonic() < akhir:
        time.sleep(0.01)


class KandidatTests(unittest.TestCase):
    def test_aturan_kandidat(self):
        self.assertEqual(RG.gesture_candidate(hasil('happy'), True, 0.5), 'happy')
        self.assertEqual(RG.gesture_candidate(hasil('happy', jenis='MAJEMUK'), True, 0.5), 'happy')
        self.assertIsNone(RG.gesture_candidate(hasil('neutral'), True, 0.5))
        self.assertIsNone(RG.gesture_candidate(hasil('happy'), False, 0.5))
        self.assertIsNone(RG.gesture_candidate(hasil('happy', 0.45), True, 0.5))
        self.assertIsNone(RG.gesture_candidate(hasil('happy', jenis='TIDAK YAKIN'), True, 0.5))

    def test_token_dan_url_wajib(self):
        with self.assertRaises(ValueError):
            RG.RobotGestureClient('http://x:8093', 'pendek')
        with self.assertRaises(ValueError):
            RG.RobotGestureClient('192.168.50.10:8093', TOKEN)


class PengirimTests(unittest.TestCase):
    def setUp(self):
        self.robot = Robot()
        self.tidur = patch.object(node.time, 'sleep')
        self.tidur.start()
        self.ev = []
        sesi = MagicMock()
        sesi.event.side_effect = lambda n, d='': self.ev.append((n, d))
        self.c = RG.RobotGestureClient(self.robot.url, TOKEN, hold_s=1.5, session=sesi)
        self.c.start()

    def tearDown(self):
        self.c.close()
        self.tidur.stop()
        self.robot.tutup()

    def jalankan(self, urutan, t0=0.0, dt=0.1):
        """urutan = [(emosi atau None, detik)]; kembalikan daftar emosi yang dikirim."""
        t, kirim = t0, []
        for emo, lama in urutan:
            for _ in range(int(round(lama / dt))):
                r = self.c.submit(hasil(emo) if emo else hasil('neutral'), emo is not None, now=t)
                if r:
                    kirim.append(r)
                    tunggu_selesai(self.c)
                t += dt
        return kirim, t

    def test_satu_gerakan_per_peragaan_dan_netral_diam(self):
        kirim, _ = self.jalankan([('happy', 5), (None, 1.5), ('neutral', 5), ('sad', 4)])
        self.assertEqual(kirim, ['happy', 'sad'])
        self.c.submit(hasil('neutral'), True, now=100)
        nama = [n for n, _ in self.ev]
        self.assertEqual(nama.count('gerak_kirim'), 2)
        self.assertEqual(nama.count('gerak_selesai'), 2)
        self.assertIn('status=dry_run_done', self.ev[-1][1])

    def test_belum_stabil_tidak_dikirim(self):
        kirim, _ = self.jalankan([('happy', 1.0), ('surprise', 1.0), ('happy', 1.0)])
        self.assertEqual(kirim, [])

    def test_kedipan_singkat_tidak_mengulang_gerakan(self):
        kirim, _ = self.jalankan([('fear', 3), ('surprise', 0.3), ('fear', 3)])
        self.assertEqual(kirim, ['fear'])

    def test_kedipan_tidak_mereset_hitungan(self):
        kirim, _ = self.jalankan([('happy', 1.0), ('surprise', 0.2), ('happy', 0.6)])
        self.assertEqual(kirim, ['happy'])

    def test_salah_baca_setengah_detik_tidak_menggerakkan_robot(self):
        # di tengah netral, marah terbaca 0,5 detik lalu hilang: robot tetap diam
        kirim, _ = self.jalankan([(None, 2), ('angry', 0.5), (None, 2)])
        self.assertEqual(kirim, [])
        # di tengah peragaan senang, sedih terbaca 0,5 detik: hanya satu gerakan senang
        kirim, _ = self.jalankan([('happy', 3), ('sad', 0.5), ('happy', 3)], t0=100.0)
        self.assertEqual(kirim, ['happy'])

    def test_emosi_sama_lagi_setelah_jeda(self):
        kirim, _ = self.jalankan([('angry', 3), (None, 1.5), ('angry', 3)])
        self.assertEqual(kirim, ['angry', 'angry'])

    def test_koneksi_gagal_jeda_panjang(self):
        self.c.url = 'http://127.0.0.1:1'
        kirim, _ = self.jalankan([('happy', 3), (None, 2), ('sad', 5)])
        self.assertEqual(kirim, ['happy'])
        self.assertIn('GAGAL', self.c.status_text())
        self.assertEqual(self.c.failed, 1)


class SesiS9Tests(unittest.TestCase):
    """Simulasi satu sesi S9: pencatat asli + pengirim + node dry-run, lalu tabel_subjek."""

    def test_tabel_subjek_dari_sesi_simulasi(self):
        import session_logger as SL
        import tabel_subjek as TS
        import analyze_session as A

        jam = [1000.0]
        robot = Robot()
        tmp = tempfile.TemporaryDirectory()
        try:
            with patch.object(SL.time, 'perf_counter', side_effect=lambda: jam[0]), \
                    patch.object(node.time, 'sleep'):
                log = SL.SessionLogger(log_dir=tmp.name, peserta='P07', sesi='S9', mode='fusi',
                                       extra_meta={'gesture_url': robot.url})
                c = RG.RobotGestureClient(robot.url, TOKEN, session=log)
                c.start()
                # (diperagakan, dikenali sistem)
                skenario = [('happy', 'happy'), ('neutral', 'neutral'), ('fear', 'surprise'),
                            ('sad', 'sad'), ('angry', 'neutral'), ('surprise', 'surprise')]
                for benar, dikenali in skenario:
                    log.set_truth(benar)
                    for _ in range(50):                          # 5 detik, 10 fps
                        pf = np.full(7, 0.02)
                        pf[EMOTIONS.index(dikenali)] = 0.88
                        r = hasil(dikenali, 0.88)
                        if c.submit(r, True, now=jam[0]):
                            tunggu_selesai(c)
                        log.log(jam[0], (0, 0, 10, 10), pf, pf, pf, r, 10.0)
                        jam[0] += 0.1
                    log.set_truth('')
                    for _ in range(20):                          # jeda 2 detik
                        pf = np.full(7, 0.02)
                        pf[4] = 0.88
                        c.submit(hasil('neutral', 0.88), True, now=jam[0])
                        log.log(jam[0], (0, 0, 10, 10), pf, pf, pf, hasil('neutral', 0.88), 10.0)
                        jam[0] += 0.1
                c.close()
                log.close()
            x = A.load_session(log.path)
            rows = TS.percobaan(x, 1.0)
        finally:
            robot.tutup()
            tmp.cleanup()
        hasilnya = [(r['emosi'], r['benar'], r['robot'], r['gerak']) for r in rows]
        self.assertEqual(hasilnya, [
            ('happy', True, 'sesuai', 'happy'),
            ('neutral', True, 'sesuai', ''),
            ('fear', False, 'salah', 'surprise'),
            ('sad', True, 'sesuai', 'sad'),
            ('angry', False, 'diam', ''),
            ('surprise', True, 'sesuai', 'surprise'),
        ])
        w = [r['waktu_gerak_s'] for r in rows if r['robot'] == 'sesuai' and r['gerak']]
        self.assertTrue(all(1.4 <= v <= 1.8 for v in w), w)        # syarat stabil 1,5 detik
        d2p = [r['deteksi_ke_perintah_s'] for r in rows if r['gerak']]
        self.assertTrue(all(v is not None and 1.4 <= v <= 1.7 for v in d2p), d2p)     # syarat stabil 1,5 s
        self.assertTrue(all(r['perintah_ke_robot_ms'] is not None for r in rows if r['gerak']))
        hw, tw = TS.tabel_waktu(rows)
        self.assertEqual(tw[-1][1], 4)                                                  # 4 gerakan dijalankan
        header, tabel = TS.tabel_robot(rows)
        self.assertEqual(tabel[-1][:3], ['Total', 6, '4 (66,7%)'])
        self.assertEqual(tabel[-1][3], '4 (66,7%)')


if __name__ == '__main__':
    unittest.main()
