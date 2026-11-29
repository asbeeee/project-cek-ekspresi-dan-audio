#!/usr/bin/env python3
"""
tabel_5_11.py - Tabel 5.11 Hasil Pengujian pada Variasi Jarak dan Pencahayaan

    python pengujian/tabel_5_11.py                       menu interaktif
    python pengujian/tabel_5_11.py jalankan S3 --peserta P01 --lux 320
    python pengujian/tabel_5_11.py hitung

Sesi S1 (terang 0,5 m), S2 (terang 1,0 m), S3 (sedang 1,5 m), S4 (redup 1,0 m).
S1 juga mengisi Tabel 5.9 dan S2 juga mengisi Tabel 5.12, jadi cukup sekali per peserta.

Wajah terdeteksi = porsi frame yang wajahnya terdeteksi Haar Cascade.
Akurasi = akurasi top-1 hasil penggabungan per frame pada peragaan emosi tunggal
(frame berlabel, 1 detik pertama tiap peragaan dibuang), sama dengan analyze_session.py.
"""
import tabel_common as T

BARIS = [('S1', '0,5 m', 'Terang (> 500 lux)', 0.85), ('S2', '1,0 m', 'Terang (> 500 lux)', 0.85),
         ('S3', '1,5 m', 'Sedang (200–500 lux)', 0.80), ('S4', '1,0 m', 'Redup (< 200 lux)', 0.70)]


def hitung(log_dir, a):
    rows, catatan, data = [], [], {}
    for kode, jarak, cahaya, target in BARIS:
        ss = T.muat(log_dir, kode)
        m = T.metrik(ss, T.SESI[kode]['settle'])
        if not m:
            rows.append([kode, jarak, cahaya, '-', '-', f'≥ {T.pct(target, 0)}', 'belum ada data'])
            continue
        acc = m['akurasi_fusi_top1']
        rows.append([kode, jarak, cahaya, T.pct(m['porsi_wajah_terdeteksi']), T.pct(acc),
                     f'≥ {T.pct(target, 0)}', T.status(acc, target)])
        lux = T.rerata_meta(ss, 'lux')
        catatan.append(f'{kode}: {len(ss)} peserta, lux rata-rata {T.num(lux, 0)}, '
                       f'percobaan benar {m["percobaan_benar"]} dari {m["percobaan"]}, '
                       f'akurasi visual saja {T.pct(m["akurasi_visual_top1"])}, '
                       f'akurasi audio saja {T.pct(m["akurasi_audio_top1"])}.')
        data[kode] = {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
    header = ['Sesi', 'Jarak', 'Pencahayaan', 'Wajah Terdeteksi', 'Akurasi', 'Target', 'Status']
    judul = 'Tabel 5.11 Hasil Pengujian pada Variasi Jarak dan Pencahayaan'
    T.cetak_tabel(judul, header, rows, [''] + catatan)
    T.simpan('tabel_5_11', judul, header, rows, catatan, data)


if __name__ == '__main__':
    T.main('5.11', 'Hasil Pengujian pada Variasi Jarak dan Pencahayaan', ['S1', 'S2', 'S3', 'S4'], hitung,
           keterangan='S1 juga untuk Tabel 5.9, S2 juga untuk Tabel 5.12.')
