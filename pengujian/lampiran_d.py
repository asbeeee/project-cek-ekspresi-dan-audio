#!/usr/bin/env python3
"""
lampiran_d.py - isi Lampiran D (Dokumentasi Pengujian) dari log pengujian real-time

    python pengujian/lampiran_d.py            (dari log_pengujian/)
    python pengujian/lampiran_d.py --coba     (dari log_coba/)

Keluaran: hasil_laporan/Lampiran_D_Data_Pengujian.docx berisi
  Tabel D.1  kondisi setiap sesi (tanggal, kamera, jarak, lux, kebisingan/SNR, mode)
  Tabel D.2  hasil setiap sesi (durasi, frame, wajah terdeteksi, akurasi, percobaan benar,
             waktu respons, FPS)
  Tabel D.3  hasil per emosi pada sesi mode penggabungan
  Tabel D.4  peragaan emosi majemuk per peserta (sesi S1)
  Gambar D.1 confusion matrix pengujian real-time (mode penggabungan)
  tempat untuk hasil pindai lembar persetujuan/pencatatan dan foto pelaksanaan (stabilo kuning)
Semua angka dihitung dengan cara yang sama seperti tabel_5_X.py dan analyze_session.py.
"""
import argparse
from datetime import datetime

import numpy as np

import tabel_common as T
from docx_mini import Dokumen

URUT_SESI = {k: i for i, k in enumerate(T.SESI)}


def settle_of(s):
    return T.SESI.get(s['meta'].get('sesi'), {}).get('settle', 1.0)


def kondisi_cahaya(m):
    c = m.get('cahaya') or '-'
    return f'{c} ({m["lux"]:.0f} lux)' if m.get('lux') not in (None, '') else c


def kondisi_bising(m):
    b = m.get('bising') or 'tenang'
    return f'{b} (SNR {T.num(float(m["snr_db"]), 1)} dB)' if m.get('snr_db') not in (None, '') else b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--coba', action='store_true')
    ap.add_argument('--log-dir', default=None)
    a = ap.parse_args()
    log_dir = T.Path(a.log_dir) if a.log_dir else (T.COBA_DIR if a.coba else T.LOG_DIR)
    ss = T.muat_semua(log_dir)
    if not ss:
        print(f'Belum ada log di {log_dir}.')
        return
    ss.sort(key=lambda s: (URUT_SESI.get(s['meta'].get('sesi'), 99), s['meta'].get('peserta', '')))
    out = T.ROOT / 'hasil_laporan'
    out.mkdir(exist_ok=True)

    doc = Dokumen()
    doc.keterangan(f'Dibuat {datetime.now():%d-%m-%Y %H:%M} dari {log_dir}. Salin isi di bawah ke Lampiran D. '
                   'Nomor tabel dan gambar memakai awalan D supaya tidak bercampur dengan nomor di BAB V.')
    for p in T.peringatan_kamera() + T.peringatan_mic():
        doc.keterangan(p)
    doc.paragraf('Lampiran ini memuat data pengujian real-time per sesi dan per peserta yang menjadi dasar Tabel 5.9 '
                 'sampai Tabel 5.15. Setiap peserta diberi kode (P01, P02, dan seterusnya) dan log pengujian hanya '
                 'berisi angka tanpa citra wajah maupun rekaman suara.')

    # ---- D.1 kondisi ----
    rows1, rows2 = [], []
    for s in ss:
        m = s['meta']
        tgl = datetime.fromisoformat(m['mulai']).strftime('%d-%m-%Y %H:%M') if m.get('mulai') else '-'
        kam = {'robot': 'robot', 'laptop': 'webcam laptop'}.get(T.kamera_dari_meta(m), '-')
        jarak = f'{T.num(float(m["jarak_m"]), 1)} m' if m.get('jarak_m') not in (None, '') else '-'
        rows1.append([m.get('sesi', '?'), m.get('peserta', '?'), tgl, kam, jarak, kondisi_cahaya(m),
                      kondisi_bising(m), m.get('mode', 'fusi')])
        r = T.metrik([s], settle_of(s))
        rows2.append([m.get('sesi', '?'), m.get('peserta', '?'), T.num(r['durasi_s'] / 60, 1), T.A.ribuan(r['frame']),
                      T.pct(r['porsi_wajah_terdeteksi']), T.pct(r['akurasi_fusi_top1']),
                      f'{r["percobaan_benar"]}/{r["percobaan"]}', T.num(r['latensi_rerata_ms'], 0),
                      T.num(r['fps_efektif'], 1)])
    doc.caption('Tabel D.1 Kondisi Setiap Sesi Pengujian Real-Time')
    doc.tabel(['Sesi', 'Peserta', 'Waktu Mulai', 'Kamera', 'Jarak', 'Pencahayaan', 'Kebisingan', 'Mode'], rows1,
              lebar=[600, 800, 1250, 900, 700, 1300, 1487, 900], sz=16)

    doc.caption('Tabel D.2 Hasil Setiap Sesi Pengujian Real-Time')
    doc.tabel(['Sesi', 'Peserta', 'Durasi (menit)', 'Frame', 'Wajah Terdeteksi', 'Akurasi', 'Percobaan Benar',
               'Waktu Respons (ms)', 'FPS'], rows2, lebar=[600, 800, 850, 800, 950, 850, 1000, 1137, 950], sz=16)
    doc.keterangan('Akurasi = top-1 hasil penggabungan per frame pada peragaan emosi tunggal (pada sesi S6/S7 sama '
                   'dengan visual saja/audio saja). Percobaan benar = peragaan yang hasil terbanyaknya sesuai. '
                   '1 detik pertama tiap peragaan dibuang (2 detik pada S7).')

    # ---- D.3 per emosi (mode fusi) ----
    fus = [s for s in ss if s['meta'].get('mode', 'fusi') == 'fusi']
    if fus:
        F = T.metrik(fus, 1.0)
        rows3 = []
        for e in T.A.EMOTIONS:
            d = F['per_emosi'].get(e)
            if d:
                rows3.append([T.A.ID[e], d['seg'], d['ok_f'], T.pct(d['fr_f'] / max(d['fr'], 1)),
                              T.pct(d['fr_v'] / max(d['fr_vn'], 1)), T.pct(d['fr_a'] / max(d['fr'], 1))])
        if rows3:
            doc.caption('Tabel D.3 Hasil per Emosi pada Sesi Mode Penggabungan')
            doc.tabel(['Emosi', 'Percobaan', 'Percobaan Benar', 'Akurasi Penggabungan', 'Akurasi Visual',
                       'Akurasi Audio'], rows3, lebar=[1300, 1100, 1300, 1450, 1400, 1387], sz=18)
            doc.keterangan(f'Sesi: {", ".join(sorted({s["meta"]["sesi"] for s in fus}))}. Akurasi visual hanya '
                           'dihitung pada frame yang wajahnya terdeteksi.')

        # ---- Gambar D.1 confusion matrix ----
        try:
            from sklearn.metrics import confusion_matrix
            S = T.A.concat(fus)
            lab = (S['truth'] != '') & np.array(['+' not in t for t in S['truth']]) & \
                  (np.nan_to_num(S['since'], nan=-1) >= 1.0)
            if lab.any():
                yt = [T.A.EMOTIONS.index(x) for x in S['truth'][lab]]
                yp = [T.A.EMOTIONS.index(x) for x in S['top1f'][lab]]
                png = out / 'cm_realtime_lampiran.png'
                T.A.plot_confusion(confusion_matrix(yt, yp, labels=range(7)), '', png)
                doc.gambar(png, 5.0)
                doc.caption('Gambar D.1 Confusion Matrix Pengujian Real-Time pada Mode Penggabungan')
        except Exception as e:                       # matplotlib/sklearn tidak tersedia: lewati gambarnya
            print(f'[lampiran] confusion matrix dilewati: {e}')

    # ---- D.4 emosi majemuk per peserta ----
    s1 = [s for s in ss if s['meta'].get('sesi') == 'S1']
    rows4 = []
    for s in s1:
        r = T.metrik([s], T.SESI['S1']['settle'])
        for x in r.get('per_majemuk') or []:
            rows4.append([s['meta']['peserta'], T.A.nama(x['kelas']).replace('+', '–'), x['percobaan'],
                          T.A.ribuan(x['frame']), T.pct(x['tepat']), T.pct(x['salah_satu_benar'])])
    if rows4:
        doc.caption('Tabel D.4 Peragaan Emosi Majemuk per Peserta (Sesi S1)')
        doc.tabel(['Peserta', 'Emosi Majemuk', 'Percobaan', 'Frame', 'Keputusan Majemuk Tepat',
                   'Minimal Satu Emosi Benar'], rows4, lebar=[1000, 1700, 1000, 900, 1700, 1637], sz=18)
        doc.keterangan('F1-score tidak dihitung per peserta karena jumlah frame per pasangan terlalu sedikit; '
                       'F1-score gabungan ada di Tabel 5.9.')

    # ---- D.5 pengiriman ke aplikasi per sesi ----
    import tabel_5_14 as APP
    R = APP.ringkas(log_dir)
    if R:
        rows5 = [[p['sesi'], p['peserta'], T.num(p['durasi'], 1), p['n'], p['ok'], T.pct(p['ok'] / p['n'] if p['n'] else
                 float('nan'))] for p in R['per_sesi']]
        doc.caption('Tabel D.5 Pengiriman Hasil Emosi ke Aplikasi Web per Sesi')
        doc.tabel(['Sesi', 'Peserta', 'Durasi (menit)', 'Kiriman', 'Berhasil', 'Persentase Berhasil'], rows5,
                  lebar=[1000, 1200, 1400, 1300, 1300, 1737], sz=18)

    # ---- tempat dokumen pindaian ----
    doc.judul('Dokumen Pengujian', 2)
    doc.paragraf('[[Hasil pindai lembar persetujuan peserta (nama dan tanda tangan dapat ditutup), lembar pencatatan '
                 'per sesi, dan lembar uji keandalan.]]', menjorok=False)
    doc.paragraf('[[Foto pelaksanaan pengujian (posisi peserta, robot, laptop, lux meter) tanpa memperlihatkan wajah '
                 'peserta yang tidak memberi izin.]]', menjorok=False)

    path = doc.simpan(out / 'Lampiran_D_Data_Pengujian.docx')
    print(f'{len(ss)} log, {len({s["meta"]["peserta"] for s in ss})} peserta.\nTersimpan: {path}')


if __name__ == '__main__':
    main()
