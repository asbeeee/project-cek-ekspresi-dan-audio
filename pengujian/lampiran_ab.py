#!/usr/bin/env python3
"""
lampiran_ab.py - potongan program untuk Lampiran A dan Lampiran B

    python pengujian/lampiran_ab.py

Mengambil fungsi-fungsi inti LANGSUNG dari kode yang dipakai (jadi selalu sama dengan
versi terakhir), lalu menyusunnya ke hasil_laporan/Lampiran_A_B_Program.docx dengan huruf
Consolas, judul tiap potongan, dan nomor baris aslinya.
  Lampiran A  Program Pemrosesan pada Laptop (fusion_webcam.py, mobile_app.py)
  Lampiran B  Program Pelatihan Model (training_yolo_.py, train_audio_cnn.py, common.py)
Ubah daftar POTONGAN di bawah bila ingin menambah atau mengurangi bagian.
"""
import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from docx_mini import Dokumen  # noqa: E402

# (judul, berkas relatif ke root, daftar sasaran)
# sasaran: 'fungsi', 'Kelas.metode', atau ('antara', pola_awal, pola_akhir) berbasis regex per baris
POTONGAN = {
    'A': ('Lampiran A Program Pemrosesan pada Laptop', [
        ('Pembacaan aliran MJPEG dari kamera robot', 'fusion_webcam.py', ['NetworkCamera._run_stream']),
        ('Pengambilan citra terbaru dari pembaca aliran', 'fusion_webcam.py', ['NetworkCamera.read_with_id']),
        ('Deteksi dan pemotongan wajah', 'fusion_webcam.py', ['detect_largest_face', 'crop_face']),
        ('Penyangga dan inferensi model suara setiap 1 detik', 'fusion_webcam.py',
         ['AudioWorker._callback', 'AudioWorker._infer_loop']),
        ('Penggabungan probabilitas dan keputusan emosi', 'fusion_webcam.py',
         ['decision_level_fusion', 'compound_emotion_decision']),
        ('Alur pemrosesan setiap citra pada program utama', 'fusion_webcam.py',
         [('antara', r'^\s*t_recv = session\.now\(\)', r"audio_level=None if args\.no_speech")]),
        ('Pengubahan hasil emosi menjadi data untuk aplikasi web', 'mobile_app.py', ['to_app_payload']),
    ]),
    'B': ('Lampiran B Program Pelatihan Model', [
        ('Pelatihan model YOLOv8n-cls', 'webcam/scripts/training_yolo_.py',
         [('antara', r'^\s*model = YOLO\(', r'^\s{4}\)\s*$')]),
        ('Ekstraksi fitur MFCC', 'common.py', ['extract_mfcc', 'load_wav_mfcc']),
        ('Arsitektur CNN audio', 'common.py', ['make_audio_cnn']),
        ('Pelatihan CNN audio', 'audio/scripts/train_audio_cnn.py', ['latih']),
    ]),
}


def cari_node(tree, nama):
    if '.' in nama:
        kelas, metode = nama.split('.', 1)
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and n.name == kelas:
                for m in n.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == metode:
                        return m
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == nama:
            return n
    raise KeyError(nama)


def ambil(berkas, sasaran):
    """Kembalikan [(baris_awal, baris_akhir, [baris kode])]."""
    teks = berkas.read_text(encoding='utf-8')
    baris = teks.splitlines()
    tree = ast.parse(teks)
    hasil = []
    for s in sasaran:
        if isinstance(s, tuple) and s[0] == 'antara':
            a = next(i for i, b in enumerate(baris) if re.search(s[1], b))
            z = next(i for i in range(a, len(baris)) if re.search(s[2], baris[i]))
            # lanjutkan sampai semua kurung yang dibuka sudah ditutup
            while sum(b.count('(') - b.count(')') for b in baris[a:z + 1]) > 0 and z + 1 < len(baris):
                z += 1
            awal, akhir = a + 1, z + 1
        else:
            n = cari_node(tree, s)
            awal = min([d.lineno for d in getattr(n, 'decorator_list', [])] + [n.lineno])
            akhir = n.end_lineno
        potong = baris[awal - 1:akhir]
        indent = min((len(b) - len(b.lstrip()) for b in potong if b.strip()), default=0)
        hasil.append((awal, akhir, [b[indent:] for b in potong]))
    return hasil


def main():
    doc = Dokumen()
    doc.keterangan('Dibuat otomatis dari kode di repositori. Salin tiap bagian ke Lampiran A dan Lampiran B; '
                   'ganti bagian berstabilo kuning dengan tautan repositori bila sudah diunggah.')
    for kunci, (judul, daftar) in POTONGAN.items():
        doc.judul(judul, 1)
        doc.paragraf(('Bagian ini memuat potongan program yang dijalankan pada laptop selama sistem beroperasi. '
                      if kunci == 'A' else
                      'Bagian ini memuat potongan program yang digunakan untuk melatih model pengenalan emosi wajah '
                      'dan suara. ')
                     + 'Program lengkap tersedia pada [[tautan repositori]].')
        for i, (sub, rel, sasaran) in enumerate(daftar, 1):
            berkas = ROOT / rel
            if not berkas.exists():
                print(f'[lewati] {rel} tidak ditemukan')
                continue
            try:
                bagian = ambil(berkas, sasaran)
            except (KeyError, StopIteration) as e:
                print(f'[lewati] {rel}: {e} tidak ditemukan')
                continue
            rentang = ', '.join(f'{a}–{z}' for a, z, _ in bagian)
            doc.judul(f'{kunci}.{i} {sub} ({Path(rel).name}, baris {rentang})', 2)
            for _, _, kode in bagian:
                doc.kode(kode)
            print(f'{kunci}.{i} {sub}: {rel} baris {rentang}')
    out = ROOT / 'hasil_laporan'
    path = doc.simpan(out / 'Lampiran_A_B_Program.docx')
    print(f'\nTersimpan: {path}')


if __name__ == '__main__':
    main()
