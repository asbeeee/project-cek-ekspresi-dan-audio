#!/usr/bin/env python3
"""
tabel_5_13.py - Tabel 5.13 Hasil Pengujian Gangguan Satu Modalitas

    python pengujian/tabel_5_13.py                       menu interaktif
    python pengujian/tabel_5_13.py jalankan S6 --peserta P01
    python pengujian/tabel_5_13.py hitung

S6 = visual saja (--mode visual, α = 1), S7 = audio saja (--mode audio, α = 0).
Akurasi = top-1 per frame pada peragaan emosi tunggal. Percobaan benar = jumlah
peragaan yang hasil terbanyaknya sama dengan emosi yang diperagakan.
S7 membuang 2 detik pertama tiap peragaan karena penyangga audio 3 detik.
"""
import tabel_common as T

BARIS = [('Visual saja', '1', 'S6', 0.70), ('Audio saja', '0', 'S7', 0.65)]


def hitung(log_dir, a):
    rows, catatan, data = [], [], {}
    for mode, alpha, kode, target in BARIS:
        ss = T.muat(log_dir, kode)
        m = T.metrik(ss, T.SESI[kode]['settle'])
        if not m:
            rows.append([mode, alpha, kode, '-', '-', f'≥ {T.pct(target, 0)}', 'belum ada data'])
            continue
        acc = m['akurasi_fusi_top1']
        rows.append([mode, alpha, kode, T.pct(acc), f'{m["percobaan_benar"]} dari {m["percobaan"]}',
                     f'≥ {T.pct(target, 0)}', T.status(acc, target)])
        salah_mode = [s['meta']['peserta'] for s in ss if s['meta'].get('mode') != T.SESI[kode]['mode']]
        catatan.append(f'{kode}: {len(ss)} peserta, wajah terdeteksi {T.pct(m["porsi_wajah_terdeteksi"])}'
                       + (f'; PERIKSA: log {", ".join(salah_mode)} tidak tercatat mode {T.SESI[kode]["mode"]}'
                          if salah_mode else '') + '.')
        data[kode] = {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
    catatan.append('Pembanding luring (Tabel 5.7): visual saja 63,56%, audio saja 47,20% (audio per penutur).')
    header = ['Mode', 'α', 'Sesi', 'Akurasi', 'Percobaan Benar', 'Target', 'Status']
    judul = 'Tabel 5.13 Hasil Pengujian Gangguan Satu Modalitas'
    T.cetak_tabel(judul, header, rows, [''] + catatan)
    T.simpan('tabel_5_13', judul, header, rows, catatan, data)


if __name__ == '__main__':
    T.main('5.13', 'Hasil Pengujian Gangguan Satu Modalitas', ['S6', 'S7'], hitung)
