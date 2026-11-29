#!/usr/bin/env python3
"""
draf_paragraf.py - draf kalimat BAB V, Simpulan BAB VI, dan Abstrak dari log pengujian

    python pengujian/draf_paragraf.py            (dari log_pengujian/)
    python pengujian/draf_paragraf.py --coba     (dari log_coba/, untuk latihan)

Mengisi titik-titik pada kalimat templat laporan dengan angka dari log real-time
(dan hasil_tabel/waktu_luring.json dari tabel_5_10.py ukur-luring). Keluaran:
  hasil_laporan/draf_paragraf.docx   bagian berstabilo kuning harus diisi/diperiksa manual
  hasil_laporan/draf_paragraf.md
Laporan tidak diubah; salin kalimat yang sudah diperiksa ke laporan secara manual.
"""
import argparse
import json
import re
from collections import Counter
from datetime import datetime

import numpy as np

import tabel_common as T
import tabel_5_14 as APP
import tabel_5_15 as S14
from docx_mini import Dokumen

KOSONG = '[[…]]'
BULAN = ['Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli', 'Agustus', 'September', 'Oktober',
         'November', 'Desember']
MONTH = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October',
         'November', 'December']
ASPEK = {1: 'cakupan kelas emosi', 2: 'ketepatan pengenalan', 3: 'deteksi emosi majemuk', 4: 'waktu respons',
         5: 'jarak dan pencahayaan', 6: 'kebisingan suara', 7: 'gangguan satu modalitas', 8: 'integrasi subsistem',
         9: 'keandalan operasi', 10: 'keselamatan dan kenyamanan', 11: 'pengelolaan data pengujian'}


def ada(x):
    return x is not None and isinstance(x, (int, float)) and np.isfinite(x)


def P(x, nd=1):
    return T.pct(x, nd) if ada(x) else KOSONG


def N(x, nd=1):
    return T.num(x, nd) if ada(x) else KOSONG


def en_pct(x):
    return f'{100 * x:.1f}%' if ada(x) else KOSONG


def st(v, target, higher=True):
    s = T.status(v, target, higher)
    return s.lower() if s in ('Tercapai', 'Belum tercapai') else KOSONG


def rentang_tanggal(ss, bulan):
    d = sorted({datetime.fromisoformat(s['meta']['mulai']).date() for s in ss if s['meta'].get('mulai')})
    if not d:
        return KOSONG
    a, b = d[0], d[-1]
    if a == b:
        return f'{a.day} {bulan[a.month - 1]} {a.year}'
    if (a.month, a.year) == (b.month, b.year):
        return f'{a.day}–{b.day} {bulan[a.month - 1]} {a.year}'
    if a.year == b.year:
        return f'{a.day} {bulan[a.month - 1]}–{b.day} {bulan[b.month - 1]} {b.year}'
    return f'{a.day} {bulan[a.month - 1]} {a.year}–{b.day} {bulan[b.month - 1]} {b.year}'


def kumpulkan(log_dir):
    ss = T.muat_semua(log_dir)
    if not ss:
        return None
    D = dict(ss=ss, M=T.metrik(ss, 1.0), peserta=sorted({s['meta']['peserta'] for s in ss}))
    D['g'] = {k: T.metrik(T.muat(log_dir, k), T.SESI[k]['settle']) for k in T.SESI}
    gv = lambda k, key: D['g'][k][key] if D['g'][k] else float('nan')   # noqa: E731
    D['gv'] = gv
    D['luring'] = json.loads((T.HASIL_DIR / 'waktu_luring.json').read_text(encoding='utf-8')) \
        if (T.HASIL_DIR / 'waktu_luring.json').exists() else {}
    s8 = T.muat(log_dir, 'S8')
    D['durasi_s8'] = max(float(np.nanmax(s['S']['t']) - np.nanmin(s['S']['t'])) for s in s8) / 60 if s8 \
        else float('nan')
    D['putus_s8'] = sum(len(S14.jeda(s)) for s in s8) if s8 else None
    pulih = [x for s in s8 for x in S14.pulih_setelah_tanda(s)] or [x for s in s8 for x in S14.jeda(s)]
    D['pulih_s8'] = max(pulih) if pulih else float('nan')
    D['app'] = APP.ringkas(log_dir)

    # emosi majemuk: pasangan terbaik/terburuk dan keluaran salah terbanyak
    g1 = D['g']['S1']
    D['majemuk'] = None
    if g1 and g1.get('per_majemuk'):
        per = g1['per_majemuk']
        S1 = T.A.concat(T.muat(log_dir, 'S1'))
        lab = (S1['truth'] != '') & (np.nan_to_num(S1['since'], nan=-1) >= T.SESI['S1']['settle'])
        pred = np.where(S1['jenis'] == 'majemuk', S1['pasangan'], S1['tampil'])
        salah = {}
        for r in per:
            mk = lab & (S1['truth'] == r['kelas']) & (pred != r['kelas'])
            if mk.any():
                lain = Counter(pred[mk]).most_common(1)[0][0]
                salah[r['kelas']] = (('emosi majemuk ' if '+' in lain else 'emosi tunggal ')
                                     + T.A.nama(lain).replace('+', '–'))
        D['majemuk'] = dict(per=per, terbaik=max(per, key=lambda r: r['f1']), terburuk=min(per, key=lambda r: r['f1']),
                            salah=salah, f1=g1['f1_makro_majemuk'], tepat=g1['majemuk_tepat'],
                            satu=g1['majemuk_salah_satu_benar'])
    return D


def nama_pasangan(c):
    return T.A.nama(c).replace('+', '–')


def susun(D):
    M, gv, mj, L = D['M'], D['gv'], D['majemuk'], D['luring']
    n = len(D['peserta'])
    bagian = []                                   # (lokasi di laporan, [paragraf], [catatan])

    # ---- 5.1.1 ----
    bagian.append(('5.1.1 Metode dan Prosedur Pengujian, paragraf kedua, kalimat pertama', [
        f'Pengujian real-time dilakukan bersama {n} peserta pada {rentang_tanggal(D["ss"], BULAN)} di [[lokasi]], '
        'setelah setiap peserta menandatangani lembar persetujuan.'],
        [f'Peserta dari log: {", ".join(D["peserta"])}. Cocokkan dengan lembar persetujuan. '
         'Kalimat lain di paragraf itu tidak berubah.']))

    # ---- 5.2.4 ----
    if mj:
        tb, tr = mj['terbaik'], mj['terburuk']
        bagian.append(('5.2.4 Analisis Keputusan Emosi Majemuk, paragraf setelah Tabel 5.9', [
            f'Pada pengujian real-time, keputusan majemuk dengan pasangan yang tepat muncul pada {P(mj["tepat"])} citra '
            f'saat peserta memperagakan emosi majemuk, dan {P(mj["satu"])} citra memuat minimal satu emosi yang benar. '
            f'*F1-score* rata-rata kombinasi emosi sebesar {P(mj["f1"])} sehingga target 60% {st(mj["f1"], .60)}. '
            f'Pasangan {nama_pasangan(tb["kelas"])} paling mudah dikenali, sedangkan pasangan '
            f'{nama_pasangan(tr["kelas"])} lebih sering dilaporkan sebagai '
            f'{mj["salah"].get(tr["kelas"], KOSONG)}.'],
            ['Persentase dihitung rata-rata antarpasangan, sama dengan baris Rata-rata Tabel 5.9. '
             'Keluaran salah terbanyak per pasangan: '
             + '; '.join(f'{nama_pasangan(k)} → {v}' for k, v in mj['salah'].items()) + '.']))
    else:
        bagian.append(('5.2.4 Analisis Keputusan Emosi Majemuk', [KOSONG], ['Belum ada peragaan majemuk di log S1.']))

    # ---- 5.2.5 ----
    lat, p95, fps = M['latensi_rerata_ms'], M['latensi_p95_ms'], M['fps_efektif']
    wj, sr = L.get('wajah', {}).get('rerata_ms', float('nan')), L.get('suara', {}).get('rerata_ms', float('nan'))
    rasio = wj / lat if ada(wj) and ada(lat) and lat > 0 else float('nan')
    arah = KOSONG if not ada(fps) else ('di atas' if fps >= 20 else 'di bawah')
    kal = [f'Waktu respons rata-rata sebesar {N(lat, 0)} ms dengan persentil ke-95 sebesar {N(p95, 0)} ms sehingga '
           f'target 300 ms {st(max(lat, p95) if ada(lat) and ada(p95) else float("nan"), 300, False)}. '
           f'Laju pemrosesan visual mencapai {N(fps)} FPS, {arah} target 20 FPS.'
           + f' Pada pengujian luring, inferensi model wajah memerlukan {N(wj)} ms per citra, sedangkan ekstraksi '
           f'MFCC dan inferensi model suara memerlukan {N(sr)} ms per potongan. '
           + (f'[[Dengan demikian, sekitar {T.pct(min(rasio, 1), 0)} waktu respons dipakai untuk inferensi model '
              'wajah, sedangkan sisanya untuk deteksi wajah, penggabungan, dan penampilan hasil; inferensi model suara '
              'berjalan terpisah setiap 1 detik sehingga tidak termasuk dalam waktu respons per citra.]]'
              if ada(rasio) else 'Dengan demikian, bagian terbesar waktu respons berasal dari [[…]].')]
    cat = ['Target 300 ms dinilai tercapai hanya bila rata-rata DAN persentil ke-95 ≤ 300 ms.']
    if not L:
        cat.append('Angka luring kosong: jalankan "python pengujian/tabel_5_10.py ukur-luring" dulu.')
    bagian.append(('5.2.5 Analisis Waktu Respons dan Laju Pemrosesan, paragraf setelah Tabel 5.10', kal, cat))

    # ---- 5.2.6 ----
    a2, a5 = gv('S2', 'akurasi_audio_top1'), gv('S5', 'akurasi_audio_top1')
    verb = KOSONG if not (ada(a2) and ada(a5)) else ('turun' if a5 < a2 - 0.005 else 'naik' if a5 > a2 + 0.005
                                                     else 'tetap')
    bagian.append(('5.2.6 Analisis Jarak, Pencahayaan, dan Kebisingan, paragraf setelah Tabel 5.12', [
        f'Pada pencahayaan terang, akurasi mencapai {P(gv("S1", "akurasi_fusi_top1"))} pada jarak 0,5 m dan '
        f'{P(gv("S2", "akurasi_fusi_top1"))} pada jarak 1,0 m. Akurasi menjadi {P(gv("S3", "akurasi_fusi_top1"))} pada '
        f'pencahayaan sedang dengan jarak 1,5 m dan {P(gv("S4", "akurasi_fusi_top1"))} pada pencahayaan redup. Pada '
        f'kondisi redup, wajah hanya terdeteksi pada {P(gv("S4", "porsi_wajah_terdeteksi"))} citra sehingga [[…]]. '
        f'Pada kebisingan sedang, akurasi audio {verb} dari {P(a2)} menjadi {P(a5)}, sedangkan akurasi penggabungan '
        f'menjadi {P(gv("S5", "akurasi_fusi_top1"))} karena [[…]].'],
        [f'Wajah terdeteksi: S1 {P(gv("S1", "porsi_wajah_terdeteksi"))}, S2 {P(gv("S2", "porsi_wajah_terdeteksi"))}, '
         f'S3 {P(gv("S3", "porsi_wajah_terdeteksi"))}, S4 {P(gv("S4", "porsi_wajah_terdeteksi"))}. '
         f'Akurasi visual saja: S4 {P(gv("S4", "akurasi_visual_top1"))} (hanya frame yang wajahnya terdeteksi).']))

    # ---- 5.2.7 ----
    a6, a7 = gv('S6', 'akurasi_fusi_top1'), gv('S7', 'akurasi_fusi_top1')
    b = lambda k: (f'{D["g"][k]["percobaan_benar"]} dari {D["g"][k]["percobaan"]}' if D['g'][k]   # noqa: E731
                   else f'{KOSONG} dari {KOSONG}')
    sel = []
    if ada(a6):
        sel.append(f'visual {T.num(100 * (a6 - .6356), 1)} poin')
    if ada(a7):
        sel.append(f'audio {T.num(100 * (a7 - .4720), 1)} poin')
    bagian.append(('5.2.7 Analisis Gangguan Satu Modalitas, paragraf setelah Tabel 5.13', [
        f'Pada mode visual saja, akurasi mencapai {P(a6)} dengan {b("S6")} percobaan benar sehingga target 70% '
        f'{st(a6, .70)}. Pada mode audio saja, akurasi sebesar {P(a7)} dengan {b("S7")} percobaan benar sehingga '
        f'target 65% {st(a7, .65)}. Hasil ini [[sejalan/tidak sejalan]] dengan pengujian luring pada Tabel 5.7, yaitu '
        '63,56% untuk visual saja dan 47,20% untuk audio saja dengan model audio per penutur. Sistem tetap '
        'menghasilkan keputusan ketika salah satu modalitas tidak tersedia, tetapi [[…]].'],
        ['Selisih real-time terhadap luring: ' + (', '.join(sel) if sel else '-') + '. Kalimat audio diubah dari '
         '"terhadap target 65%" menjadi "sehingga target 65% ..." agar statusnya tertulis.']))

    # ---- 5.2.8 pengiriman ke aplikasi ----
    R = D.get('app')
    if R:
        sesi = ', '.join(sorted({p['sesi'] for p in R['per_sesi']}))
        kal = (f'Selama sesi {sesi}, sebanyak {T.A.ribuan(R["n"])} kiriman dikirim ke server aplikasi dengan '
               f'{P(R["ok"] / R["n"])} kiriman berhasil. Waktu kirim rata-rata {N(R["rtt_rerata"])} ms dengan persentil '
               f'ke-95 {N(R["rtt_p95"])} ms. Pengiriman berjalan pada utas terpisah sehingga tidak menambah waktu '
               'respons per citra. Hasil yang tampil pada aplikasi sesuai dengan hasil pada laptop pada [[…]] dari [[…]] '
               'pengamatan.')
        if R['putus']:
            kal += (f' Ketika koneksi diputus sesaat, program tetap berjalan dan kiriman kembali berhasil '
                    f'{N(R["pulih_maks"])} detik setelah koneksi tersambung kembali.')
        bagian.append(('5.2.8 Analisis Pengiriman Hasil ke Aplikasi Web, paragraf setelah Tabel 5.14', [kal],
                       [f'Waktu pulih dihitung {R["sumber_pulih"]}.' if R['putus'] else
                        'Belum ada koneksi yang diputus dengan sengaja; kalimat pemulihan tidak dibuat.']))
    else:
        bagian.append(('5.2.8 Analisis Pengiriman Hasil ke Aplikasi Web', [KOSONG],
                       ['Belum ada log pengiriman (*_kirim.csv). Jalankan S8 dengan pengiriman ke aplikasi.']))

    # ---- Tabel 5.16 baris 6 ----
    a4, a2f = gv('S4', 'akurasi_fusi_top1'), gv('S2', 'akurasi_fusi_top1')
    cat = []
    if ada(a4) and ada(a2f) and a4 >= a2f:
        cat.append('PERIKSA: akurasi redup TIDAK lebih rendah dari terang 1,0 m, jadi temuan nomor 6 perlu diganti.')
    bagian.append(('5.2.10 Tabel 5.16 baris 6 (kolom Temuan | Penjelasan dan Penyebab)', [
        f'Akurasi turun pada pencahayaan redup ({P(a4)})',
        f'Wajah hanya terdeteksi pada {P(gv("S4", "porsi_wajah_terdeteksi"))} citra karena [[…]]'], cat))

    # ---- status kriteria Tabel 5.15 ----
    f1 = mj['f1'] if mj else float('nan')
    status = {1: 'Tercapai', 2: 'Tercapai', 3: T.status(f1, .60),
              4: S14.semua_tercapai((lat, 300, False), (p95, 300, False), (fps, 20, True)),
              5: S14.semua_tercapai((gv('S1', 'akurasi_fusi_top1'), .85, True), (a2f, .85, True),
                                    (gv('S3', 'akurasi_fusi_top1'), .80, True), (a4, .70, True)),
              6: S14.semua_tercapai((a2f, .80, True), (gv('S5', 'akurasi_fusi_top1'), .70, True)),
              7: S14.semua_tercapai((a6, .70, True), (a7, .65, True)),
              9: T.status(D['durasi_s8'], 30)}
    ok = [ASPEK[i] for i in sorted(status) if status[i] == 'Tercapai']
    no = [ASPEK[i] for i in sorted(status) if status[i] == 'Belum tercapai']
    belum_data = [ASPEK[i] for i in sorted(status) if status[i] not in ('Tercapai', 'Belum tercapai')]
    manual = [ASPEK[i] for i in (8, 10, 11)]

    # ---- 6.1 Simpulan ----
    bagian.append(('6.1 Simpulan butir b, kalimat terakhir', [
        f'Pada pengujian real-time, *F1-score* rata-rata emosi majemuk sebesar {P(f1)}[[, sehingga target 60% '
        f'{st(f1, .60)}]].'], []))
    bagian.append(('6.1 Simpulan butir c, kalimat kedua', [
        f'Pada pengujian real-time bersama {n} peserta, alur kamera robot hingga tampilan berjalan tanpa pemindahan '
        f'data manual dengan waktu respons rata-rata {N(lat, 0)} ms, dan sistem beroperasi selama '
        f'{N(D["durasi_s8"], 0)} menit tanpa berhenti.'], []))
    bagian.append(('6.1 Simpulan butir d (kriteria keberhasilan)', [
        f'Dari sebelas kriteria keberhasilan pada Tabel 5.15, [[{len(ok) + 3}]] kriteria tercapai, yaitu '
        + ', '.join(ok + [f'[[{m}]]' for m in manual]) + f', sedangkan {len(no)} kriteria belum tercapai, yaitu '
        + (', '.join(no) if no else '-') + '. Kriteria yang belum tercapai terutama disebabkan oleh [[…]].'],
        ['Bagian kuning menganggap kriteria 8, 10, dan 11 tercapai; pastikan dari hasil UF-01, UF-07, dan lembar '
         'persetujuan.'] + ([f'Belum ada data: {", ".join(belum_data)}.'] if belum_data else [])))

    # ---- Abstrak ----
    a_rep = a2f
    bagian.append(('Abstrak (menggantikan "[diisi: hasil pengujian real-time dan kesimpulan]")', [
        f'Pada pengujian real-time bersama {n} peserta, sistem menghasilkan waktu respons rata-rata {N(lat, 0)} ms '
        f'pada {N(fps)} FPS dengan akurasi penggabungan {P(a_rep)} pada pencahayaan terang dan jarak 1,0 m, sedangkan '
        f'*F1-score* rata-rata emosi majemuk sebesar {P(f1)}. [[kalimat kesimpulan]]'],
        ['Akurasi yang dipakai adalah sesi S2 (terang, 1,0 m, ruang tenang) sebagai kondisi acuan.']))
    lat_en = f'{lat:.0f}' if ada(lat) else KOSONG
    fps_en = f'{fps:.1f}' if ada(fps) else KOSONG
    bagian.append(('Abstract (replacing "[diisi: real-time test results and conclusion]")', [
        f'In real-time testing with {n} participants, the system achieved an average response time of {lat_en} ms '
        f'at {fps_en} FPS and a fusion accuracy of {en_pct(a_rep)} under bright lighting at 1.0 m, while the average '
        f'compound-emotion *F1-score* was {en_pct(f1)}. [[concluding sentence]]'], []))
    return bagian


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--coba', action='store_true', help='pakai log_coba/')
    ap.add_argument('--log-dir', default=None)
    a = ap.parse_args()
    log_dir = T.Path(a.log_dir) if a.log_dir else (T.COBA_DIR if a.coba else T.LOG_DIR)
    D = kumpulkan(log_dir)
    if not D:
        print(f'Belum ada log di {log_dir}.')
        return
    bagian = susun(D)
    peringatan = T.peringatan_kamera() + T.peringatan_mic()

    doc = Dokumen()
    doc.judul('Draf Kalimat Hasil Pengujian Real-Time', 0)
    doc.keterangan(f'Dibuat {datetime.now():%d-%m-%Y %H:%M} dari {log_dir} ({len(D["ss"])} log, '
                   f'{len(D["peserta"])} peserta). Bagian berstabilo kuning harus diisi atau diperiksa manual. '
                   'Salin ke laporan setelah diperiksa; skrip ini tidak mengubah laporan.')
    for p in peringatan:
        doc.keterangan(p)
    md = ['# Draf kalimat hasil pengujian real-time', '', *peringatan, '']
    print('\n'.join(md))
    for lokasi, paragraf, catatan in bagian:
        doc.judul(lokasi, 2)
        md.append(f'## {lokasi}\n')
        print(f'\n== {lokasi} ==')
        for p in paragraf:
            doc.paragraf(p)
            md.append(p + '\n')
            print(re.sub(r'\[\[(.*?)\]\]', r'«\1»', p).replace('*', ''))
        for c in catatan:
            doc.keterangan('Catatan: ' + c)
            md.append(f'> {c}\n')
            print(f'   (catatan: {c})')
    out = T.ROOT / 'hasil_laporan'
    doc.simpan(out / 'draf_paragraf.docx')
    (out / 'draf_paragraf.md').write_text('\n'.join(md), encoding='utf-8')
    print(f'\nTersimpan: {out / "draf_paragraf.docx"} (bagian «...» = stabilo kuning, isi manual)')


if __name__ == '__main__':
    main()
