"""Jalankan dari root repo:  python -m unittest discover -s robot/tests -v

ROS diganti stub; tes ini tidak pernah menyentuh robot. Yang diuji: isi
config/gestures.yaml, aturan keamanan node, dan HTTP-nya.
"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'robot/ainex_emotion_gesture'
spec = importlib.util.spec_from_file_location('emotion_gesture_node', PKG / 'scripts/emotion_gesture_node.py')
node = importlib.util.module_from_spec(spec)
ros = MagicMock()
ros.is_shutdown.return_value = False
with patch.dict(sys.modules, {'rospy': ros, 'std_msgs': MagicMock(), 'std_msgs.msg': MagicMock()}):
    spec.loader.exec_module(node)

CONFIG = yaml.safe_load((PKG / 'config/gestures.yaml').read_text(encoding='utf-8'))
# Senang di config memakai action group bawaan (greet). Tes gerakan kepala memakai anggukan lama.
ANGGUK = [{'t': 0.3, 'turun': 0.06}, {'t': 0.3, 'turun': -0.03}, {'t': 0.3, 'turun': 0.06},
          {'t': 0.3, 'turun': -0.03}, {'t': 0.3, 'turun': 0}]
KONFIG_ANGGUK = copy.deepcopy(CONFIG)
KONFIG_ANGGUK['gerakan']['happy'] = dict(nama='Senang - angguk', langkah=copy.deepcopy(ANGGUK))
TOKEN = 'test-token-123456'


def tanpa_tidur():
    return patch.object(node.time, 'sleep')


class ConfigTests(unittest.TestCase):
    def test_enam_emosi_netral_tidak_ada(self):
        g, _, _, _ = node.susun_gerakan(copy.deepcopy(CONFIG))
        self.assertEqual(sorted(g), sorted(node.EMOSI_BERGERAK))
        self.assertNotIn('neutral', g)

    def test_semua_gerakan_dalam_batas_dan_kembali_ke_tengah(self):
        for pan in (False, True):
            cfg = copy.deepcopy(CONFIG)
            cfg['pan']['aktif'] = pan
            g, tilt, p, _ = node.susun_gerakan(cfg)
            for emosi, x in g.items():
                gerak = [s for s in x['langkah'] if s[0] == 'gerak']
                if x['aksi'] and not x['langkah']:
                    continue
                if x['pose']:
                    self.assertFalse(gerak, emosi)
                    continue
                self.assertTrue(gerak, emosi)
                self.assertTrue(all(tilt['min'] <= s[2] <= tilt['maks'] for s in gerak), emosi)
                self.assertEqual(gerak[-1][2], 0.30, emosi)
                if pan:
                    self.assertEqual(gerak[-1][3], p['tengah'], emosi)
                else:
                    self.assertTrue(all(s[3] is None for s in gerak), emosi)
                self.assertLessEqual(x['durasi'], node.MAKS_DURASI_S)

    def test_tanpa_pan_memakai_cadangan(self):
        cfg = copy.deepcopy(CONFIG)
        cfg['gerakan']['happy'] = dict(nama='uji', langkah=[{'t': 0.6, 'kanan': 0.2}, {'t': 0.6, 'kanan': 0}],
                                       langkah_tanpa_pan=[{'t': 0.6, 'turun': 0.1}, {'t': 0.6, 'turun': 0}])
        g, _, _, _ = node.susun_gerakan(cfg)
        self.assertEqual([s[2] for s in g['happy']['langkah']], [0.2, 0.3])
        self.assertIn('tanpa pan', g['happy']['nama'])
        del cfg['gerakan']['happy']['langkah_tanpa_pan']
        with self.assertRaises(ValueError):
            node.susun_gerakan(cfg)

    def test_gerakan_berbeda_satu_sama_lain(self):
        g, _, _, _ = node.susun_gerakan(copy.deepcopy(CONFIG))
        pola = {e: repr(x['aksi']) + repr(x['pose']) + repr([s[:3] if s[0] == 'gerak' else s for s in x['langkah']])
                for e, x in g.items()}
        self.assertEqual(len(set(pola.values())), len(pola))

    def test_menolak_config_berbahaya(self):
        rusak = []
        c = copy.deepcopy(KONFIG_ANGGUK); c['gerakan']['happy']['langkah'][0]['turun'] = 0.50; rusak.append(c)     # lewat batas
        c = copy.deepcopy(KONFIG_ANGGUK); c['gerakan']['happy']['langkah'][-1]['turun'] = 0.05; rusak.append(c)    # tidak kembali
        c = copy.deepcopy(KONFIG_ANGGUK); c['gerakan']['happy']['langkah'][0]['turun'] = 0.45; rusak.append(c)     # terlalu cepat
        c = copy.deepcopy(CONFIG); c['gerakan']['neutral'] = {'langkah': [{'t': 1, 'turun': 0}]}; rusak.append(c)
        c = copy.deepcopy(CONFIG); c['tilt']['maks_offset'] = 0.8; rusak.append(c)                          # batas keras
        c = copy.deepcopy(CONFIG); c['gerakan']['happy']['aksi'] = '../rm'; rusak.append(c)
        c = copy.deepcopy(CONFIG); c['tilt']['tengah'] = 0.60; rusak.append(c)
        for i, cfg in enumerate(rusak):
            with self.assertRaises(ValueError, msg=str(i)):
                node.susun_gerakan(cfg)


class PenggerakTests(unittest.TestCase):
    def setUp(self):
        self.cfg = copy.deepcopy(KONFIG_ANGGUK)
        self.cfg['jeda_s'] = 0
        self.p = node.Penggerak(self.cfg, True)
        self.ev = dict(event_id='uji-1', emotion='happy', confidence=0.9)

    def test_dry_run_dan_duplikat(self):
        with tanpa_tidur():
            self.assertEqual(self.p.gerak(self.ev)[1]['status'], 'dry_run_done')
            self.assertEqual(self.p.gerak(self.ev)[1]['status'], 'duplicate_ignored')
        self.assertIsNone(self.p.manager)
        self.assertFalse(self.p.pub)

    def test_permintaan_ditolak(self):
        self.assertEqual(self.p.gerak(dict(self.ev, emotion='neutral')), (422, {'status': 'neutral_no_gesture'}))
        self.assertEqual(self.p.gerak(dict(self.ev, emotion='bingung'))[0], 400)
        self.assertEqual(self.p.gerak(dict(self.ev, confidence=0.2))[0], 422)
        for ubah in (dict(confidence=float('nan')), dict(confidence=True), dict(event_id=''), dict(emotion=None)):
            self.assertEqual(self.p.gerak(dict(self.ev, **ubah))[0], 400)
        self.assertFalse(self.p.seen)

    def test_sibuk_ditolak_tanpa_antre(self):
        with self.p.lock:
            self.assertEqual(self.p.gerak(self.ev)[0], 409)
        self.assertFalse(self.p.seen)

    def test_jeda_antar_gerakan(self):
        self.p.jeda = 5
        with tanpa_tidur():
            self.assertEqual(self.p.gerak(self.ev)[0], 200)
            self.assertEqual(self.p.gerak(dict(self.ev, event_id='uji-2'))[1]['status'], 'cooldown')

    def test_live_butuh_kalibrasi(self):
        self.cfg['perangkat_sudah_dicek'] = False   # config asli sudah true setelah robot dicek
        with self.assertRaises(ValueError):
            node.Penggerak(self.cfg, False)

    def _live(self):
        self.p.dry_run = False
        tilt = MagicMock()
        tilt.get_num_connections.return_value = 1
        self.p.pub = {'tilt': tilt}
        self.p.msg = MagicMock(side_effect=lambda **kw: kw)
        return tilt

    def test_live_mengirim_headstate_sesuai_urutan(self):
        tilt = self._live()
        with tanpa_tidur():
            self.assertEqual(self.p.gerak(dict(self.ev, emotion='happy'))[0], 200)
        dikirim = [c.args[0]['position'] for c in tilt.publish.call_args_list]
        self.assertEqual(dikirim, [0.24, 0.33, 0.24, 0.33, 0.30])

    def test_gerbang_emosi_live(self):
        self._live()
        self.p.emosi_live = ['happy']
        self.assertEqual(self.p.gerak(dict(self.ev, emotion='sad'))[0], 403)

    def test_pengendali_tidak_ada_menghentikan_node(self):
        tilt = self._live()
        tilt.get_num_connections.return_value = 0
        with tanpa_tidur(), patch.object(node.time, 'monotonic', side_effect=[0, 0, 0, 5, 5, 5, 5, 5]):
            self.assertEqual(self.p.gerak(self.ev)[0], 500)
        tilt.publish.assert_not_called()
        self.assertEqual(self.p.gerak(dict(self.ev, event_id='uji-2'))[0], 503)

    def test_pan_aktif_ikut_dikirim(self):
        self.cfg['pan']['aktif'] = True
        self.cfg['gerakan']['happy'] = dict(nama='uji pan', langkah=[{'t': 0.6, 'kanan': 0.2}, {'tahan': 0.5},
                                                                     {'t': 0.6, 'kanan': 0}])
        self.p = node.Penggerak(self.cfg, True)
        self._live()
        pan = MagicMock()
        pan.get_num_connections.return_value = 1
        self.p.pub['pan'] = pan
        with tanpa_tidur():
            self.assertEqual(self.p.gerak(dict(self.ev, emotion='happy'))[0], 200)
        self.assertEqual(pan.publish.call_count, 2)
        self.assertEqual(pan.publish.call_args.args[0]['position'], 0.0)


class AksiTests(unittest.TestCase):
    """Senang memakai action group bawaan: lama dibaca dari .d6a dan node menunggu sampai selesai."""

    def setUp(self):
        import sqlite3
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        con = sqlite3.connect(str(Path(self.tmp.name) / 'greet.d6a'))
        con.execute('CREATE TABLE ActionGroup ([Index] INTEGER, Time INTEGER, Servo1 INTEGER)')
        con.executemany('INSERT INTO ActionGroup VALUES (?, ?, ?)', [(1, 500, 500), (2, 700, 520), (3, 300, 500)])
        con.commit()
        con.close()
        self.cfg = copy.deepcopy(CONFIG)
        self.cfg['folder_aksi'] = self.tmp.name
        self.cfg['jeda_s'] = 0

    def tearDown(self):
        self.tmp.cleanup()

    def test_senang_memakai_greet(self):
        g, _, _, _ = node.susun_gerakan(copy.deepcopy(CONFIG))
        self.assertEqual(g['happy']['aksi'], 'greet')

    def test_lama_aksi_dari_d6a(self):
        self.assertAlmostEqual(node.lama_aksi(Path(self.tmp.name) / 'greet.d6a'), 1.5)
        self.assertIsNone(node.lama_aksi(Path(self.tmp.name) / 'tidak_ada.d6a'))
        p = node.Penggerak(self.cfg, True)
        self.assertAlmostEqual(p.gerakan['happy']['durasi'], 1.5)

    def test_live_menolak_bila_greet_tidak_ada(self):
        cfg = copy.deepcopy(CONFIG)
        cfg['perangkat_sudah_dicek'] = True
        cfg['folder_aksi'] = str(Path(self.tmp.name) / 'kosong')
        with patch.dict(sys.modules, {'ainex_interfaces': MagicMock(), 'ainex_interfaces.msg': MagicMock()}):
            with self.assertRaises(ValueError):
                node.Penggerak(cfg, False)

    def test_live_menunggu_aksi_selesai(self):
        p = node.Penggerak(self.cfg, True)
        p.dry_run = False
        p.manager = MagicMock()                     # run_action langsung kembali
        with patch.object(node.time, 'sleep') as tidur:
            kode, isi = p.gerak(dict(event_id='a1', emotion='happy', confidence=0.9))
        self.assertEqual(kode, 200)
        p.manager.run_action.assert_called_once_with('greet')
        self.assertTrue(any(c.args[0] > 1.4 for c in tidur.call_args_list), tidur.call_args_list)


class PoseTests(unittest.TestCase):
    """Gerakan tangan: hanya servo lengan, kembali ke posisi awal, skala, dan urutan kirim."""

    def setUp(self):
        self.cfg = copy.deepcopy(CONFIG)

    def test_hanya_servo_lengan_dan_kembali_ke_awal(self):
        g, _, _, servo = node.susun_gerakan(self.cfg)
        self.assertEqual(sorted(e for e, x in g.items() if x['pose']), ['angry', 'disgust', 'fear', 'sad', 'surprise'])
        awal = {servo['id'][n]: v for n, v in servo['awal'].items()}
        for e, x in g.items():
            for s in x['pose']:
                if s[0] == 'pose' and s[2]:
                    self.assertTrue(all(i in (13, 14, 15, 16, 19, 20) for i, _ in s[2]), e)
            akhir_lengan = [s[2] for s in x['pose'] if s[0] == 'pose' and s[2]][-1:] or [None]
            if akhir_lengan[0]:
                self.assertEqual(dict(akhir_lengan[0]), awal, e)
            akhir_kepala = [s[3] for s in x['pose'] if s[0] == 'pose' and s[3] is not None]
            if akhir_kepala:
                self.assertEqual(akhir_kepala[-1], 0.30, e)

    def test_skala_memperkecil_gerakan(self):
        self.cfg['servo']['skala'] = 1.0
        g1, _, _, _ = node.susun_gerakan(copy.deepcopy(self.cfg))
        self.cfg['servo']['skala'] = 0.5
        g5, _, _, _ = node.susun_gerakan(copy.deepcopy(self.cfg))
        penuh = dict(g1['sad']['pose'][1][2])[20]           # r_el_yaw saat tangan di depan dada
        setengah = dict(g5['sad']['pose'][1][2])[20]
        self.assertEqual(penuh, 600)
        self.assertEqual(setengah, 725)                     # 850 + 0,5 * (600 - 850)

    def test_menolak_pose_berbahaya(self):
        rusak = []
        c = copy.deepcopy(CONFIG); c['servo']['id']['r_knee'] = 5; rusak.append(c)                     # servo kaki
        c = copy.deepcopy(CONFIG); c['gerakan']['sad']['pose'][1]['sendi']['r_el_yaw'] = 300; rusak.append(c)  # lewat batas
        c = copy.deepcopy(CONFIG); c['servo']['id']['r_el_pitch'] = 18; rusak.append(c)                 # tanpa awal/batas
        c = copy.deepcopy(CONFIG); c['gerakan']['sad']['pose'][3]['sendi']['r_el_yaw'] = 700; rusak.append(c)  # tidak kembali
        c = copy.deepcopy(CONFIG); c['gerakan']['sad']['pose'][1]['t'] = 0.2; c['servo']['skala'] = 1.0; rusak.append(c)  # terlalu cepat
        c = copy.deepcopy(CONFIG); c['gerakan']['sad']['langkah'] = [{'t': 1, 'turun': 0}]; rusak.append(c)  # dicampur
        c = copy.deepcopy(CONFIG); c['gerakan']['sad']['pose'][-1]['turun'] = 0.05; rusak.append(c)          # kepala tidak kembali
        c = copy.deepcopy(CONFIG); c['servo']['skala'] = 1.5; rusak.append(c)
        for i, cfg in enumerate(rusak):
            with self.assertRaises(ValueError, msg=str(i)):
                node.susun_gerakan(cfg)

    def test_live_kepala_dulu_lalu_lengan(self):
        p = node.Penggerak(self.cfg, True)
        p.dry_run = False
        urutan = []
        tilt = MagicMock()
        tilt.get_num_connections.return_value = 1
        tilt.publish.side_effect = lambda m: urutan.append(('kepala', m['position']))
        p.pub = {'tilt': tilt}
        p.msg = MagicMock(side_effect=lambda **kw: kw)
        p.manager = MagicMock()
        p.manager.set_servos_position.side_effect = lambda ms, pos: urutan.append(('lengan', ms, dict(pos)[20]))
        with tanpa_tidur():
            self.assertEqual(p.gerak(dict(event_id='p1', emotion='sad', confidence=0.9))[0], 200)
        self.assertEqual(urutan, [('kepala', -0.10), ('lengan', 1000, 850), ('lengan', 1000, 600),
                                  ('lengan', 1000, 850), ('kepala', 0.30)])

    def test_live_membuka_motionmanager_bila_ada_pose(self):
        cfg = copy.deepcopy(KONFIG_ANGGUK)
        cfg['perangkat_sudah_dicek'] = True
        mm = MagicMock()
        modul = MagicMock()
        modul.MotionManager.return_value = mm
        with patch.dict(sys.modules, {'ainex_interfaces': MagicMock(), 'ainex_interfaces.msg': MagicMock(),
                                      'ainex_kinematics': MagicMock(), 'ainex_kinematics.motion_manager': modul}):
            p = node.Penggerak(cfg, False)
        self.assertIs(p.manager, mm)
        modul.MotionManager.assert_called_once_with(str(Path(cfg['folder_aksi'])))   # pemisah path ikut OS


class HttpTests(unittest.TestCase):
    def setUp(self):
        cfg = copy.deepcopy(CONFIG)
        cfg['jeda_s'] = 0
        self.p = node.Penggerak(cfg, True)
        self.server = node.ThreadingHTTPServer(('127.0.0.1', 0), node.buat_handler(self.p, TOKEN))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = 'http://127.0.0.1:%d' % self.server.server_port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def kirim(self, path, body=None, token=TOKEN):
        req = Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                      headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'},
                      method='GET' if body is None else 'POST')
        try:
            with urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except HTTPError as e:
            return e.code, json.loads(e.read())

    def test_token_wajib(self):
        self.assertEqual(self.kirim('/status', token='salah-salah-salah')[0], 401)
        self.assertEqual(self.kirim('/gesture', dict(event_id='a', emotion='happy', confidence=1), token='x')[0], 401)

    def test_status_dan_gerak(self):
        code, st = self.kirim('/status')
        self.assertEqual(code, 200)
        self.assertTrue(st['dry_run'])
        with tanpa_tidur():
            code, hasil = self.kirim('/gesture', dict(event_id='a1', emotion='surprise', confidence=0.8))
        self.assertEqual((code, hasil['status']), (200, 'dry_run_done'))
        self.assertEqual(self.kirim('/lain')[0], 404)


if __name__ == '__main__':
    unittest.main()
