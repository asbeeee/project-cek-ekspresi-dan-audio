"""
face_select.py - memilih satu wajah dari hasil Haar Cascade
============================================================
Haar Cascade kadang menandai pola di latar yang ramai (poster, rak, kain
bermotif, tumpukan barang) sebagai wajah. Versi lama selalu mengambil kotak
TERBESAR, sehingga kotak latar yang kebetulan lebih besar mengalahkan wajah
peserta yang duduk di tengah.

Sekarang setiap kandidat diberi skor

    skor = luas_relatif x bobot_tengah x bonus_lanjut

  luas_relatif  luas kotak dibagi luas frame, jadi wajah yang dekat tetap
                diutamakan.
  bobot_tengah  exp(-d^2 / (2 sigma^2)). d adalah jarak pusat kotak ke pusat
                frame, dinormalkan terhadap setengah lebar dan setengah tinggi
                frame: 0 di tengah, 1 di tepi kiri/kanan/atas/bawah, sekitar
                1,41 di sudut.
  bonus_lanjut  BONUS kali bila kotak tumpang-tindih (IoU >= IOU_MIN) dengan
                wajah yang terpilih sebelumnya, supaya kotak tidak melompat ke
                latar ketika pola latar sesaat terbaca lebih besar.

Kandidat yang bobot_tengah-nya di bawah AMBANG (pusatnya dekat tepi atau sudut
frame) dibuang, kecuali kotak itu menyambung wajah sebelumnya. Kalau semua
kandidat dibuang, frame dianggap tanpa wajah dan program memakai hasil visual
terakhir, sama seperti saat Haar Cascade tidak menemukan wajah.

Dengan sigma = 0.40: kotak di tengah berbobot 1; di tengah-tengah antara pusat
dan tepi (d = 0,5) 0,46; di tepi (d = 1) 0,04, jadi dibuang. Kotak latar di
d = 0,5 baru menang bila luasnya lebih dari dua kali luas wajah di tengah, dan
setelah wajah terpilih, bonus lanjut membuatnya harus lebih dari empat kali.

sigma = 0 mematikan semua aturan ini: kotak terbesar dipilih seperti versi lama.
"""
import math

import cv2

DEFAULT_SIGMA = 0.40     # lebar bias ke tengah; 0 = pilih kotak terbesar (perilaku lama)
DEFAULT_AMBANG = 0.10    # bobot_tengah minimum; di bawah ini kandidat dibuang
DEFAULT_BONUS = 2.0      # pengali skor untuk kotak yang menyambung wajah sebelumnya
DEFAULT_IOU_MIN = 0.30   # tumpang-tindih minimum agar dianggap wajah yang sama
BATAS_HILANG = 15        # frame berturut-turut tanpa wajah sebelum kotak lama dilupakan


def luas(box):
    return box[2] * box[3]


def iou(a, b):
    """Intersection over union dua kotak (x, y, w, h)."""
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    irisan = iw * ih
    gabung = luas(a) + luas(b) - irisan
    return irisan / gabung if gabung > 0 else 0.0


def bobot_tengah(box, lebar, tinggi, sigma=DEFAULT_SIGMA):
    """1 di pusat frame, makin kecil ke arah tepi (lihat docstring modul)."""
    if sigma <= 0:
        return 1.0
    cx = box[0] + box[2] / 2.0
    cy = box[1] + box[3] / 2.0
    dx = (cx - lebar / 2.0) / (lebar / 2.0)
    dy = (cy - tinggi / 2.0) / (tinggi / 2.0)
    return math.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))


def pilih_wajah(boxes, lebar, tinggi, prev=None, sigma=DEFAULT_SIGMA, ambang=DEFAULT_AMBANG,
                bonus=DEFAULT_BONUS, iou_min=DEFAULT_IOU_MIN):
    """Kembalikan satu kotak (x, y, w, h) dari daftar kandidat, atau None."""
    boxes = [tuple(int(v) for v in b) for b in boxes]
    if not boxes:
        return None
    if sigma <= 0:
        return max(boxes, key=luas)
    terbaik, skor_terbaik = None, -1.0
    for b in boxes:
        bt = bobot_tengah(b, lebar, tinggi, sigma)
        lanjut = prev is not None and iou(b, prev) >= iou_min
        if bt < ambang and not lanjut:
            continue
        skor = luas(b) / float(lebar * tinggi) * bt * (bonus if lanjut else 1.0)
        if skor > skor_terbaik:
            terbaik, skor_terbaik = b, skor
    return terbaik


class PemilihWajah:
    """Deteksi wajah dengan Haar Cascade lalu pilih satu wajah per frame.

    Menyimpan kotak terpilih sebelumnya untuk bonus lanjut. Kotak lama dilupakan
    setelah BATAS_HILANG frame berturut-turut tanpa wajah.
    """

    def __init__(self, detector, min_size=80, min_neighbors=5, sigma=DEFAULT_SIGMA,
                 ambang=DEFAULT_AMBANG, bonus=DEFAULT_BONUS, iou_min=DEFAULT_IOU_MIN,
                 batas_hilang=BATAS_HILANG):
        self.detector = detector
        self.min_size = int(min_size)
        self.min_neighbors = int(min_neighbors)
        self.sigma = float(sigma)
        self.ambang = float(ambang)
        self.bonus = float(bonus)
        self.iou_min = float(iou_min)
        self.batas_hilang = int(batas_hilang)
        self.prev = None
        self.hilang = 0
        self.kandidat = []

    def __call__(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=self.min_neighbors,
                                               minSize=(self.min_size, self.min_size))
        self.kandidat = [tuple(int(v) for v in f) for f in faces]
        tinggi, lebar = frame.shape[:2]
        box = pilih_wajah(self.kandidat, lebar, tinggi, self.prev, self.sigma, self.ambang,
                          self.bonus, self.iou_min)
        if box is None:
            self.hilang += 1
            if self.hilang > self.batas_hilang:
                self.prev = None
        else:
            self.prev, self.hilang = box, 0
        return box

    def gambar_kandidat_lain(self, frame, terpilih):
        """Kotak abu-abu tipis untuk kandidat yang tidak dipilih (bantu cek di layar)."""
        for b in self.kandidat:
            if terpilih is not None and tuple(b) == tuple(terpilih):
                continue
            x, y, w, h = b
            cv2.rectangle(frame, (x, y), (x + w, y + h), (150, 150, 150), 1)
        return frame
