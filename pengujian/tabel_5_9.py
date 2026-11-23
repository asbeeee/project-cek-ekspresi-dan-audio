#!/usr/bin/env python3
"""
tabel_5_9.py - Tabel 5.9 Hasil Peragaan Emosi Majemuk pada Pengujian Real-Time

    python pengujian/tabel_5_9.py                 menu interaktif
    python pengujian/tabel_5_9.py jalankan --peserta P01 --lux 620
    python pengujian/tabel_5_9.py hitung

Sesi S1 (terang, 0,5 m): 7 emosi tunggal × 2, lalu 4 emosi majemuk × 1 dengan tombol
h/j/k/l. Log S1 yang sama juga dipakai Tabel 5.11, jadi tidak perlu diulang.

F1 per emosi majemuk dihitung per frame: TP = memperagakan pasangan itu dan sistem
memutuskan majemuk pasangan itu; FN = memperagakan pasangan itu tetapi keluarannya lain;
FP = memperagakan emosi lain (tunggal maupun majemuk) tetapi sistem memutuskan pasangan
itu. F1 = 2TP / (2TP + FP + FN). Baris rata-rata = rerata antarpasangan.
"""
from collections import Counter

import numpy as np

import tabel_common as T

URUT = ['happy+surprise', 'angry+disgust', 'fear+surprise', 'angry+sad']   # urutan baris di laporan


def nama(c):
    return T.A.nama(c).replace('+', '–')


def hitung(log_dir, a):
    ss = T.muat(log_dir, 'S1')
    sumber = 'S1'
    if not ss:                                   # cadangan: sesi fusi mana pun yang berisi peragaan majemuk
        ss = [s for s in T.muat_semua(log_dir) if s['meta'].get('mode', 'fusi') == 'fusi'
              and any('+' in t for t in s['S']['truth'])]
        sumber = ', '.join(sorted({s['meta']['sesi'] for s in ss})) or '-'
    if not ss:
        print(f'\nBelum ada log S1 di {log_dir}. Jalankan sesi S1 dulu.')
        return
    settle = T.SESI['S1']['settle']
    m = T.metrik(ss, settle)
    if not m.get('per_majemuk'):
        print('\nLog S1 ada, tetapi belum ada peragaan emosi majemuk (tombol h/j/k/l).')
        return
    per = {r['kelas']: r for r in m['per_majemuk']}

    # keluaran yang paling sering muncul saat pasangan diperagakan tetapi tidak tepat
    S = T.A.concat(ss)
    lab = (S['truth'] != '') & (np.nan_to_num(S['since'], nan=-1) >= settle)
    pred = np.where(S['jenis'] == 'majemuk', S['pasangan'], S['tampil'])

    rows, info = [], []
    for c in URUT + [c for c in per if c not in URUT]:
        r = per.get(c)
        if not r:
            rows.append([nama(c), 0, '-', '-', '-'])
            continue
        rows.append([nama(c), r['percobaan'], T.pct(r['tepat']), T.pct(r['salah_satu_benar']), T.num(r['f1'], 2)])
        mk = lab & (S['truth'] == c) & (pred != c)
        if mk.any():
            (lain, n), = Counter(pred[mk]).most_common(1)
            jenis = 'majemuk' if '+' in lain else 'tunggal'
            info.append(f'  {nama(c)}: keluaran salah terbanyak = {jenis} {T.A.nama(lain)} '
                        f'({T.pct(n / int((lab & (S["truth"] == c)).sum()))} dari frame peragaan)')
    rows.append(['Rata-rata', sum(r['percobaan'] for r in per.values()), T.pct(m['majemuk_tepat']),
                 T.pct(m['majemuk_salah_satu_benar']), T.num(m['f1_makro_majemuk'], 2)])

    terbaik = max(per.values(), key=lambda r: r['f1'])
    terburuk = min(per.values(), key=lambda r: r['f1'])
    catatan = [
        f'Sumber: sesi {sumber}, {len({s["meta"]["peserta"] for s in ss})} peserta, '
        f'{T.A.ribuan(m["frame_majemuk_diperagakan"])} frame peragaan majemuk; '
        f'{T.num(settle, 0)} detik pertama tiap peragaan tidak dihitung.',
        f'F1-score rata-rata {T.pct(m["f1_makro_majemuk"])} -> target 60%: {T.status(m["f1_makro_majemuk"], 0.60)}.',
        f'Pasangan paling mudah dikenali: {nama(terbaik["kelas"])} (F1 {T.num(terbaik["f1"], 2)}); '
        f'paling sulit: {nama(terburuk["kelas"])} (F1 {T.num(terburuk["f1"], 2)}).',
        'Untuk kalimat "lebih sering dilaporkan sebagai ...":',
    ] + info
    header = ['Emosi Majemuk Diperagakan', 'Jumlah Percobaan', 'Keputusan Majemuk Tepat',
              'Minimal Satu Emosi Benar', 'F1-Score']
    judul = 'Tabel 5.9 Hasil Peragaan Emosi Majemuk pada Pengujian Real-Time'
    T.cetak_tabel(judul, header, rows, [''] + catatan)
    T.simpan('tabel_5_9', judul, header, rows, catatan)


if __name__ == '__main__':
    T.main('5.9', 'Hasil Peragaan Emosi Majemuk', ['S1'], hitung,
           keterangan='Sesi S1 juga mengisi Tabel 5.11 (baris S1), jadi cukup dijalankan sekali per peserta.')
