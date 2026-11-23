#!/usr/bin/env python3
"""
tabel_5_15.py - Tabel 5.15 Capaian Kriteria Keberhasilan (baris 3-11) + sesi S8

    python pengujian/tabel_5_15.py                       menu interaktif
    python pengujian/tabel_5_15.py jalankan --peserta P01     sesi S8 (keandalan, >= 30 menit)
    python pengujian/tabel_5_15.py hitung

Baris 3-8 merangkum Tabel 5.9-5.14 dari log yang sama. Baris 9 dari sesi S8:
  * lama beroperasi = durasi log S8 terpanjang
  * kamera robot: koneksi terputus = jeda tanpa frame baru lebih dari 1 detik, waktu pulih =
    dari tombol m (ditekan saat kabel dicolok kembali) sampai frame berikutnya
  * webcam laptop: koneksi terputus dan waktu pulih diambil dari pengiriman ke aplikasi web
    (Tabel 5.14), karena webcam tidak melewati jaringan
Baris 8, 10, dan 11 sebagian berupa pernyataan; angkanya dicetak, statusnya diisi manual.
"""
import numpy as np

import tabel_common as T
import tabel_5_14 as APP


def jeda(s, batas=1.0):
    t = s['S']['t']
    d = np.diff(t)
    return [float(x) for x in d[d > batas]]


def pulih_setelah_tanda(s):
    t = s['S']['t']
    out = []
    for e in s['events']:
        if e.get('kejadian') == 'tanda':
            te = float(e['t_rel_s'])
            sesudah = t[t > te]
            if len(sesudah):
                out.append(float(sesudah[0] - te))
    return out


def semua_tercapai(*pasangan):
    st = [T.status(v, tg, hi) for v, tg, hi in pasangan]
    if any(x == 'belum ada data' for x in st):
        return 'belum ada data'
    return 'Tercapai' if all(x == 'Tercapai' for x in st) else 'Belum tercapai'


def hitung(log_dir, a):
    ss_all = T.muat_semua(log_dir)
    if not ss_all:
        print(f'\nBelum ada log di {log_dir}.')
        return
    M = T.metrik(ss_all, 1.0)
    g = {k: T.metrik(T.muat(log_dir, k), T.SESI[k]['settle']) for k in T.SESI}
    acc = {k: (g[k]['akurasi_fusi_top1'] if g[k] else float('nan')) for k in g}
    f1 = g['S1'].get('f1_makro_majemuk', float('nan')) if g['S1'] else float('nan')
    nan = float('nan')

    s8 = T.muat(log_dir, 'S8')
    R = APP.ringkas(log_dir)
    if s8:
        dur = max(float(np.nanmax(s['S']['t']) - np.nanmin(s['S']['t'])) for s in s8) / 60
        robot = any(T.kamera_dari_meta(s['meta']) == 'robot' for s in s8)
        if robot:                                # putus = jeda aliran kamera robot
            putus8 = sum(len(jeda(s)) for s in s8)
            pulih = [x for s in s8 for x in pulih_setelah_tanda(s)]
            sumber_pulih = 'dari aliran kamera robot, sejak tombol m'
            if not pulih:
                pulih = [x for s in s8 for x in jeda(s)]
                sumber_pulih = 'dari aliran kamera robot, lama jeda tanpa frame'
            pulih_txt = T.num(max(pulih), 1) if pulih else '-'
        elif R:                                  # webcam: putus = koneksi ke server aplikasi
            putus8 = R['putus']
            pulih_txt = T.num(R['pulih_maks'], 1) if np.isfinite(R['pulih_maks']) else '-'
            sumber_pulih = f'dari pengiriman ke aplikasi web, {R["sumber_pulih"]}'
        else:
            putus8, pulih_txt, sumber_pulih = 0, '-', 'webcam laptop tanpa pengiriman ke aplikasi'
    else:
        dur, putus8, pulih_txt, sumber_pulih = nan, 0, '-', ''
    putus_total = sum(len(jeda(s)) for s in ss_all)
    app_txt = (f'{T.pct(R["ok"] / R["n"])} kiriman ke aplikasi web berhasil (Tabel 5.14)' if R
               else '…,…% kiriman ke aplikasi web berhasil (Tabel 5.14)')
    peserta = sorted({s['meta']['peserta'] for s in ss_all})

    rows = [
        ['3', 'Deteksi emosi majemuk', f'F1-score rata-rata {T.pct(f1)} pada peragaan emosi majemuk (Tabel 5.9)',
         T.status(f1, 0.60)],
        ['4', 'Waktu respons', f'Rata-rata {T.ms(M["latensi_rerata_ms"])}, persentil ke-95 '
         f'{T.ms(M["latensi_p95_ms"])}; {T.num(M["fps_efektif"])} FPS (Tabel 5.10)',
         semua_tercapai((M['latensi_rerata_ms'], 300, False), (M['latensi_p95_ms'], 300, False),
                        (M['fps_efektif'], 20, True))],
        ['5', 'Jarak dan pencahayaan', f'{T.pct(acc["S1"])} (terang, 0,5 m); {T.pct(acc["S2"])} (terang, 1,0 m); '
         f'{T.pct(acc["S3"])} (sedang, 1,5 m); {T.pct(acc["S4"])} (redup) (Tabel 5.11)',
         semua_tercapai((acc['S1'], .85, True), (acc['S2'], .85, True), (acc['S3'], .80, True), (acc['S4'], .70, True))],
        ['6', 'Kebisingan suara', f'{T.pct(acc["S2"])} (SNR > 20 dB); {T.pct(acc["S5"])} (SNR 10–20 dB) (Tabel 5.12)',
         semua_tercapai((acc['S2'], .80, True), (acc['S5'], .70, True))],
        ['7', 'Gangguan satu modalitas', f'{T.pct(acc["S6"])} (visual saja); {T.pct(acc["S7"])} (audio saja) '
         '(Tabel 5.13)', semua_tercapai((acc['S6'], .70, True), (acc['S7'], .65, True))],
        ['8', 'Integrasi subsistem', f'... (UF-01, UF-07); {putus_total} kali koneksi terputus tercatat selama '
         f'pengujian; {app_txt}', 'isi manual'],
        ['9', 'Keandalan operasi', f'Sistem beroperasi selama {T.num(dur, 0)} menit tanpa berhenti; koneksi terputus '
         f'{putus8} kali dan pulih dalam {pulih_txt} detik (sesi S8)', T.status(dur, 30)],
        ['10', 'Keselamatan dan kenyamanan', f'... pada seluruh {len(ss_all)} sesi pengujian', 'isi manual'],
        ['11', 'Pengelolaan data pengujian', f'{len(peserta)} peserta ({", ".join(peserta)}) tercatat di log; '
         'cocokkan dengan lembar persetujuan', 'isi manual'],
    ]
    catatan = ['Status baris 4-7 hanya "Tercapai" bila SEMUA bagiannya memenuhi target.',
               f'Waktu pulih baris 9 dihitung {sumber_pulih}.' if sumber_pulih else
               'Belum ada log S8 untuk baris 9.',
               'Baris 1 dan 2 (cakupan kelas dan akurasi luring 70,88%) tidak berasal dari log real-time.']
    header = ['No', 'Aspek', 'Hasil Terukur', 'Status']
    judul = 'Tabel 5.15 Capaian Kriteria Keberhasilan (baris 3–11)'
    T.cetak_tabel(judul, header, rows, [''] + catatan)
    T.simpan('tabel_5_14', judul, header, rows, catatan)


if __name__ == '__main__':
    T.main('5.15', 'Capaian Kriteria Keberhasilan (dan sesi S8)', ['S8'], hitung,
           keterangan='Jalankan S8 sekali saja (satu peserta cukup), minimal 30 menit, sebaiknya dengan pengiriman '
                      'ke aplikasi (dipakai juga Tabel 5.14).')
