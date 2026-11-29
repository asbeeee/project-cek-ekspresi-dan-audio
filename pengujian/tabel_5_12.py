#!/usr/bin/env python3
"""
tabel_5_12.py - Tabel 5.12 Hasil Pengujian pada Variasi Kebisingan

    python pengujian/tabel_5_12.py                       menu interaktif
    python pengujian/tabel_5_12.py jalankan S5 --peserta P01 --snr 15
    python pengujian/tabel_5_12.py hitung

Sesi S2 (ruang tenang, SNR > 20 dB; juga baris S2 di Tabel 5.11) dan S5 (suara latar
diputar, SNR 10–20 dB). SNR = tingkat suara ucapan dikurangi tingkat suara latar (dB),
diukur dengan aplikasi pengukur desibel lalu dimasukkan saat menjalankan sesi.

Akurasi audio = top-1 model suara saja; akurasi penggabungan = top-1 hasil fusi.
Status dinilai dari akurasi penggabungan, sama dengan analyze_session.py.
"""
import tabel_common as T

BARIS = [('S2', 'Rendah (SNR > 20 dB)', 0.80), ('S5', 'Sedang (SNR 10–20 dB)', 0.70)]


def hitung(log_dir, a):
    rows, catatan, data = [], [], {}
    for kode, bising, target in BARIS:
        ss = T.muat(log_dir, kode)
        m = T.metrik(ss, T.SESI[kode]['settle'])
        if not m:
            rows.append([kode, bising, '-', '-', '-', f'≥ {T.pct(target, 0)}', 'belum ada data'])
            continue
        snr = T.rerata_meta(ss, 'snr_db')
        acc = m['akurasi_fusi_top1']
        rows.append([kode, bising, f'{T.num(snr)} dB' if snr == snr else '-', T.pct(m['akurasi_audio_top1']),
                     T.pct(acc), f'≥ {T.pct(target, 0)}', T.status(acc, target)])
        n_snr = sum(1 for s in ss if s['meta'].get('snr_db') not in (None, ''))
        catatan.append(f'{kode}: {len(ss)} peserta (SNR diisi pada {n_snr}), akurasi visual saja '
                       f'{T.pct(m["akurasi_visual_top1"])}, percobaan benar {m["percobaan_benar"]} dari '
                       f'{m["percobaan"]}.')
        data[kode] = {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
    header = ['Sesi', 'Kebisingan', 'SNR Terukur', 'Akurasi Audio', 'Akurasi Penggabungan', 'Target', 'Status']
    judul = 'Tabel 5.12 Hasil Pengujian pada Variasi Kebisingan'
    T.cetak_tabel(judul, header, rows, [''] + catatan)
    T.simpan('tabel_5_12', judul, header, rows, catatan, data)


if __name__ == '__main__':
    T.main('5.12', 'Hasil Pengujian pada Variasi Kebisingan', ['S2', 'S5'], hitung,
           keterangan='S2 juga untuk Tabel 5.11 (cukup sekali per peserta).')
