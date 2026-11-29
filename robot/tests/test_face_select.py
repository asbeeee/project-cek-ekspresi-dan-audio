"""Jalankan dari root repo:  python -m unittest robot.tests.test_face_select -v
(atau ikut semua: python -m unittest discover -s robot/tests -v)

Menguji face_select.py: pemilihan wajah yang condong ke tengah frame dan ke
wajah sebelumnya. Detektor Haar diganti tiruan, jadi tidak butuh kamera.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import face_select as FS  # noqa: E402

W, H = 640, 480
TENGAH = (270, 170, 100, 100)          # wajah peserta di tengah, 100 x 100


class DetektorTiruan:
    """Mengembalikan daftar kotak yang sudah disiapkan, satu daftar per frame."""

    def __init__(self, urutan):
        self.urutan = list(urutan)

    def detectMultiScale(self, gray, **kw):
        return np.array(self.urutan.pop(0) if self.urutan else [], dtype=int).reshape(-1, 4)


class TestPilihWajah(unittest.TestCase):
    def test_latar_besar_di_pojok_kalah_dari_wajah_tengah(self):
        pojok = (0, 0, 180, 180)        # 3,2 kali luas wajah, tapi di pojok kiri atas
        self.assertEqual(FS.pilih_wajah([pojok, TENGAH], W, H), TENGAH)

    def test_latar_besar_di_samping_kalah_dari_wajah_tengah(self):
        samping = (440, 160, 140, 140)  # 2 kali luas wajah, pusat di d = 0,59
        self.assertEqual(FS.pilih_wajah([samping, TENGAH], W, H), TENGAH)

    def test_satu_satunya_kandidat_di_tepi_dibuang(self):
        tepi = (560, 200, 80, 80)       # pusat di tepi kanan
        self.assertIsNone(FS.pilih_wajah([tepi], W, H))

    def test_wajah_agak_ke_samping_tetap_terpilih(self):
        agak = (420, 150, 110, 110)     # peserta duduk agak ke kanan
        self.assertEqual(FS.pilih_wajah([agak], W, H), agak)

    def test_sigma_nol_sama_dengan_versi_lama(self):
        pojok = (0, 0, 180, 180)
        self.assertEqual(FS.pilih_wajah([pojok, TENGAH], W, H, sigma=0), pojok)

    def test_wajah_sebelumnya_diutamakan(self):
        geser = (275, 172, 100, 100)    # wajah sama, bergeser sedikit
        latar = (150, 120, 150, 150)    # 2,25 kali luas, pusat d = 0,23
        self.assertEqual(FS.pilih_wajah([latar, geser], W, H), latar)
        self.assertEqual(FS.pilih_wajah([latar, geser], W, H, prev=TENGAH), geser)

    def test_kandidat_kosong(self):
        self.assertIsNone(FS.pilih_wajah([], W, H))

    def test_iou(self):
        self.assertAlmostEqual(FS.iou(TENGAH, TENGAH), 1.0)
        self.assertEqual(FS.iou(TENGAH, (0, 0, 10, 10)), 0.0)


class TestPemilihWajah(unittest.TestCase):
    def test_mengingat_lalu_melupakan_wajah(self):
        frame = np.zeros((H, W, 3), np.uint8)
        latar = (150, 120, 150, 150)
        geser = (275, 172, 100, 100)
        urutan = [[TENGAH], [latar, geser]] + [[]] * (FS.BATAS_HILANG + 1) + [[latar, geser]]
        pw = FS.PemilihWajah(DetektorTiruan(urutan))
        self.assertEqual(pw(frame), TENGAH)
        self.assertEqual(pw(frame), geser)          # bonus lanjut menahan kotak di wajah
        for _ in range(FS.BATAS_HILANG + 1):
            self.assertIsNone(pw(frame))
        self.assertIsNone(pw.prev)                  # sudah dilupakan
        self.assertEqual(pw(frame), latar)          # tanpa ingatan, skor biasa yang menentukan

    def test_kotak_dikembalikan_sebagai_int(self):
        frame = np.zeros((H, W, 3), np.uint8)
        pw = FS.PemilihWajah(DetektorTiruan([[TENGAH]]))
        box = pw(frame)
        self.assertTrue(all(isinstance(v, int) for v in box))
        pw.gambar_kandidat_lain(frame, box)         # tidak boleh error


if __name__ == '__main__':
    unittest.main()
