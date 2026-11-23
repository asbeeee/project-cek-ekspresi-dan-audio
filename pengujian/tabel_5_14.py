#!/usr/bin/env python3
"""
tabel_5_14.py - Tabel 5.14 Hasil Pengujian Pengiriman Hasil Emosi ke Aplikasi Web

    python pengujian/tabel_5_14.py                         menu interaktif
    python pengujian/tabel_5_14.py jalankan --peserta P01 --web_url https://...
    python pengujian/tabel_5_14.py hitung

Hanya sisi pengirim yang diuji (mobile_app.py pada laptop); tampilan dan fungsi aplikasi
web adalah bagian anggota tim. Sumber data: berkas *_kirim.csv yang ditulis fusion_webcam.py
bila dijalankan dengan --web_url (biasanya sesi S8, 30 menit). Setiap kiriman tercatat
dengan status HTTP dan waktu bolak-balik laptop -> server aplikasi.

  kiriman berhasil   HTTP 2xx
  ditolak            HTTP 400/401 (payload atau API key salah)
  gagal              tidak tersambung, waktu habis, atau HTTP lain
  pemulihan          dari tombol m (ditekan saat koneksi tersambung kembali) sampai kiriman
                     berhasil pertama sesudahnya; tanpa tombol m: dari kiriman gagal pertama
                     sampai kiriman berhasil berikutnya
Kesesuaian hasil di HP dengan di laptop diamati manual dan diisi sendiri.
"""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import tabel_common as T


def baca_kirim(log_dir):
    """[(meta, baris_kirim, kejadian)] untuk setiap log yang punya *_kirim.csv."""
    out = []
    for f in sorted(Path(log_dir).glob('*_kirim.csv')):
        base = str(f)[:-len('_kirim.csv')]
        meta = {}
        if Path(base + '_meta.json').exists():
            meta = json.loads(Path(base + '_meta.json').read_text(encoding='utf-8'))
            T._DIPAKAI.setdefault(base + '.csv', {'meta': meta})
        with open(f, newline='', encoding='utf-8') as fh:
            rows = list(csv.DictReader(fh))
        ev = []
        if Path(base + '_kejadian.csv').exists():
            with open(base + '_kejadian.csv', newline='', encoding='utf-8') as fh:
                ev = list(csv.DictReader(fh))
        if rows:
            out.append((meta, rows, ev))
    return out


def _ok(r):
    try:
        return 200 <= int(r['http']) < 300
    except (TypeError, ValueError):
        return False


def _ditolak(r):
    return r.get('http') in ('400', '401')


def ringkas(log_dir):
    data = baca_kirim(log_dir)
    if not data:
        return None
    semua = [r for _, rows, _ in data for r in rows]
    ok = [r for r in semua if _ok(r)]
    rtt = np.array([float(r['rtt_ms']) for r in ok if r.get('rtt_ms')])
    tolak = sum(_ditolak(r) for r in semua)
    putus, pulih, sumber_pulih = 0, [], 'sejak kiriman gagal pertama'
    pulih_m = []
    per_sesi = []
    for meta, rows, ev in data:
        # jeda gagal -> berhasil
        mulai = None
        for r in rows:
            if not _ok(r) and not _ditolak(r):
                if mulai is None:
                    mulai = float(r['t_detik'])
                    putus += 1
            elif _ok(r) and mulai is not None:
                pulih.append(float(r['t_detik']) - mulai)
                mulai = None
        # dari tombol m sampai kiriman berhasil berikutnya (jam dinding)
        waktu_ok = sorted(datetime.fromisoformat(r['waktu']) for r in rows if _ok(r))
        for e in ev:
            if e.get('kejadian') == 'tanda':
                te = datetime.fromisoformat(e['waktu'])
                nxt = next((w for w in waktu_ok if w > te), None)
                if nxt is not None:
                    pulih_m.append((nxt - te).total_seconds())
        n_ok = sum(_ok(r) for r in rows)
        dur = (float(rows[-1]['t_detik']) - float(rows[0]['t_detik'])) / 60 if len(rows) > 1 else 0.0
        per_sesi.append(dict(sesi=meta.get('sesi', '?'), peserta=meta.get('peserta', '?'), n=len(rows), ok=n_ok,
                             durasi=dur, kamera=T.kamera_dari_meta(meta)))
    if pulih_m:
        pulih, sumber_pulih = pulih_m, 'sejak tombol m'
    return dict(n=len(semua), ok=len(ok), tolak=tolak, gagal=len(semua) - len(ok) - tolak,
                rtt_rerata=float(rtt.mean()) if len(rtt) else float('nan'),
                rtt_p95=float(np.percentile(rtt, 95)) if len(rtt) else float('nan'),
                rtt_maks=float(rtt.max()) if len(rtt) else float('nan'),
                putus=putus, pulih_maks=max(pulih) if pulih else float('nan'), sumber_pulih=sumber_pulih,
                per_sesi=per_sesi, status=dict((s, sum(r.get('status') == s for r in semua))
                                                for s in ('detected', 'uncertain', 'no_face', 'paused')))


def hitung(log_dir, a):
    R = ringkas(log_dir)
    if not R:
        print(f'\nBelum ada *_kirim.csv di {log_dir}. Jalankan sesi (biasanya S8) dengan pengiriman ke aplikasi.')
        return
    sesi = ', '.join(sorted({p['sesi'] for p in R['per_sesi']}))
    dur = sum(p['durasi'] for p in R['per_sesi'])
    ms = lambda x: T.ms(x, 1)            # noqa: E731
    rows = [
        ['Jumlah kiriman', f'{T.A.ribuan(R["n"])} kiriman', f'Sesi {sesi} (sekitar {T.num(dur, 0)} menit)'],
        ['Kiriman berhasil', f'{T.pct(R["ok"] / R["n"])} ({T.A.ribuan(R["ok"])} dari {T.A.ribuan(R["n"])})',
         'Server membalas HTTP 2xx'],
        ['Kiriman gagal atau ditolak', f'{R["gagal"] + R["tolak"]} kiriman',
         f'{R["gagal"]} gagal tersambung, {R["tolak"]} ditolak server'],
        ['Waktu kirim rata-rata', ms(R['rtt_rerata']), 'Bolak-balik laptop ke server aplikasi'],
        ['Waktu kirim persentil ke-95', ms(R['rtt_p95']), f'Maksimum {ms(R["rtt_maks"])}'],
        ['Kesesuaian hasil pada aplikasi', 'isi manual: … dari … pengamatan sesuai',
         'Dibandingkan dengan hasil pada laptop'],
        ['Pemulihan setelah koneksi terputus',
         (f'{R["putus"]} kali terputus, pulih dalam {T.num(R["pulih_maks"], 1)} detik'
          if R['putus'] or np.isfinite(R['pulih_maks']) else 'tidak ada koneksi terputus'),
         'Program tetap berjalan selama terputus'],
    ]
    catatan = [f'Jenis kiriman: {R["status"]["detected"]} hasil emosi, {R["status"]["uncertain"]} tidak yakin, '
               f'{R["status"]["no_face"]} wajah tidak terdeteksi. Kiriman hanya dibuat saat hasil berubah atau '
               'secara berkala, jadi jumlahnya lebih kecil dari jumlah frame.',
               f'Waktu pulih dihitung {R["sumber_pulih"]}.' if R['putus'] else
               'Belum ada koneksi yang diputus dengan sengaja.',
               'Per sesi: ' + '; '.join(f'{p["sesi"]} {p["peserta"]}: {p["ok"]}/{p["n"]} berhasil'
                                        for p in R['per_sesi']) + '.']
    header = ['Ukuran', 'Hasil', 'Keterangan']
    judul = 'Tabel 5.14 Hasil Pengujian Pengiriman Hasil Emosi ke Aplikasi Web'
    T.cetak_tabel(judul, header, rows, [''] + catatan)
    T.simpan('tabel_5_14', judul, header, rows, catatan, {k: v for k, v in R.items()})


if __name__ == '__main__':
    T.main('5.14', 'Hasil Pengujian Pengiriman Hasil Emosi ke Aplikasi Web', ['S8'], hitung,
           keterangan='Jalankan S8 (30 menit) dengan pengiriman ke aplikasi; S8 yang sama dipakai Tabel 5.15 baris 9.')
