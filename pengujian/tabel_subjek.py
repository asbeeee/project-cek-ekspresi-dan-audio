#!/usr/bin/env python3
"""
tabel_subjek.py - Tabel Uji Emosi per Subjek dan Respons Gerakan Robot

    python pengujian/tabel_subjek.py                          menu interaktif
    python pengujian/tabel_subjek.py jalankan --peserta P01    sesi S9: 7 emosi x 3, robot bergerak
    python pengujian/tabel_subjek.py hitung                    tabel dari log S9
    python pengujian/tabel_subjek.py hitung_lama               tabel dari log S1-S5 yang sudah ada

Permintaan pembimbing: selain angka akurasi gabungan (Tabel 5.1 dst.), tunjukkan
hasil tiap orang yang benar-benar diuji, per emosi.

Satu percobaan = satu kali tombol emosi ditekan sampai tombol 0 (satu segmen di log).
Percobaan BENAR bila emosi teratas hasil fusi yang paling sering muncul selama
percobaan itu sama dengan emosi yang diperagakan. Detik pertama (settle) dibuang
karena peserta masih berganti ekspresi. Aturan ini sama dengan kolom percobaan
di analyze_session.py, jadi angkanya bisa dibandingkan.

Respons robot per percobaan (hanya untuk log yang memakai --gesture_url):
  emosi selain Netral   sesuai = gerakan pertama yang dijalankan robot adalah emosi itu
                        salah  = robot menjalankan gerakan emosi lain
                        diam   = robot tidak bergerak
  Netral                sesuai = robot diam
                        salah  = robot bergerak
Gerakan dihitung DIJALANKAN bila di *_kejadian.csv ada gerak_kirim dan gerak_selesai
HTTP 200 dengan id yang sama, dikirim antara awal percobaan sampai 1 detik setelah
tombol 0. Log hanya membuktikan perintah selesai dijalankan node robot; kesesuaian
gerakan fisik tetap diamati operator dan dicatat di lembar pengujian.

Waktu respons robot (tabel ketiga), untuk setiap gerakan yang dijalankan:
  terdeteksi          = frame pertama dari rangkaian frame yang memicu gerakan itu, yaitu
                        frame dengan wajah terdeteksi, keputusan tunggal/majemuk, keyakinan
                        >= gesture_min_conf, dan emosi teratas sama dengan gerakan (celah
                        <= 0,3 detik dianggap tidak memutus rangkaian, sama seperti robot_gesture.py)
  terdeteksi -> perintah  = waktu sampai perintah dikirim (syarat stabil 1,5 detik ada di sini)
  perintah -> robot bergerak = setengah dari (waktu bolak-balik HTTP dikurangi lama gerakan di
                        robot). Lama gerakan diambil dari jawaban robot (dur=) bila ada di log,
                        kalau tidak dihitung dari gestures.yaml. Ini perkiraan waktu kirim satu
                        arah lewat LAN, karena jam laptop dan robot tidak disamakan.
  mulai peragaan -> terdeteksi = dari tombol emosi ditekan; 0 bila ekspresi sudah terdeteksi
                        sebelum tombol ditekan.
"""
import csv
from collections import Counter, defaultdict

import numpy as np

import tabel_common as T

NOMOR = '5.X'                       # isi nomor tabel di laporan (Tabel 5.16 sudah dipakai Temuan)
URUT = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']    # urutan tombol 1-7
SESI_LAMA = ['S1', 'S2', 'S3', 'S4', 'S5']
SISA_S = 1.0                         # gerakan sampai 1 detik setelah tombol 0 masih milik percobaan itu
CELAH_S = 0.3                        # sama dengan gap_s di robot_gesture.py
GESTURES_YAML = T.ROOT / 'robot/ainex_emotion_gesture/config/gestures.yaml'


def nama(e):
    return T.A.nama(e)


def _kv(teks):
    return dict(x.split('=', 1) for x in str(teks or '').split() if '=' in x)


def _angka(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def gerakan_dijalankan(events):
    """Gerakan yang selesai dijalankan robot (HTTP 200), urut waktu kirim.

    Tiap item: dict(t, emosi, ms, dur, status). ms = waktu bolak-balik HTTP (termasuk lama
    gerakan), dur = lama gerakan menurut robot (hanya ada di log baru).
    """
    selesai = {}
    for e in events:
        if e.get('kejadian') == 'gerak_selesai':
            kv = _kv(e.get('keterangan'))
            if kv.get('http') == '200' and kv.get('status') != 'duplicate_ignored':
                selesai[kv.get('id')] = kv
    out = []
    for e in events:
        if e.get('kejadian') == 'gerak_kirim':
            kv = _kv(e.get('keterangan'))
            done = selesai.get(kv.get('id'))
            if done:
                out.append(dict(t=float(e['t_rel_s']), emosi=kv.get('emosi', ''), ms=_angka(done.get('ms')),
                                dur=_angka(done.get('dur')), status=done.get('status', '')))
    return sorted(out, key=lambda g: g['t'])


def durasi_nominal():
    """{emosi: (detik live, detik dry-run)} dari gestures.yaml, mengikuti cara node menunggu."""
    try:
        import yaml
        cfg = yaml.safe_load(GESTURES_YAML.read_text(encoding='utf-8'))
    except Exception:
        return {}
    pan = (cfg.get('pan') or {}).get('aktif') is True
    out = {}
    for e, g in (cfg.get('gerakan') or {}).items():
        langkah = g.get('pose') or g.get('langkah') or []
        if 'pose' not in g and not pan and any(isinstance(st, dict) and 'kanan' in st for st in langkah):
            langkah = g.get('langkah_tanpa_pan') or langkah
        try:
            live = sum(st['tahan'] if 'tahan' in st else st['t'] + 0.05 for st in langkah)
            dry = sum(st['tahan'] if 'tahan' in st else st['t'] for st in langkah)
        except (KeyError, TypeError):
            continue
        out[e] = (live, dry)
    return out


def kandidat_per_frame(x):
    """Emosi yang layak memicu gerakan pada tiap frame (aturan robot_gesture.py), '' bila tidak ada."""
    S, meta = x['S'], x['meta']
    min_conf = _angka(meta.get('gesture_min_conf')) or 0.5
    with open(x['path'], newline='', encoding='utf-8') as f:
        p1 = np.array([_angka(r.get('p1')) or 0.0 for r in csv.DictReader(f)])
    ok = (S['face'] == 1) & np.isin(S['jenis'], ['tunggal', 'majemuk']) & (p1 >= min_conf) & (S['top1f'] != 'neutral')
    return np.where(ok, S['top1f'], '')


def waktu_terdeteksi(t, kand, t_kirim, emosi):
    """Awal rangkaian frame berkandidat `emosi` yang berakhir saat perintah dikirim."""
    k = int(np.searchsorted(t, t_kirim + 0.05, side='right')) - 1
    awal, terakhir = None, None
    while k >= 0:
        if kand[k] == emosi:
            awal = terakhir = t[k]
        elif terakhir is not None and terakhir - t[k] > CELAH_S:
            break
        elif terakhir is None and t_kirim - t[k] > CELAH_S:
            break
        k -= 1
    return awal


def pakai_robot(x):
    return bool(x['meta'].get('gesture_url'))


def percobaan(x, settle):
    """Semua percobaan emosi tunggal dalam satu sesi, berurutan."""
    S, meta = x['S'], x['meta']
    gerak = gerakan_dijalankan(x['events']) if pakai_robot(x) else []
    kand = kandidat_per_frame(x) if gerak else None
    nominal = durasi_nominal() if gerak else {}
    seg = S['seg']
    segmen = []
    for sid in sorted(set(int(v) for v in seg[np.isfinite(seg)])):
        mk = seg == sid
        idx = np.flatnonzero(mk)
        mulai = float(S['t'][idx[0]] - S['since'][idx[0]])
        segmen.append((sid, S['truth'][idx[0]], mulai, float(S['t'][idx[-1]]), mk))
    out = []
    for i, (sid, t, mulai, akhir, mk) in enumerate(segmen):
        if not t or '+' in t:
            continue
        pakai = mk & (np.nan_to_num(S['since'], nan=-1) >= settle)
        if not pakai.any():                       # tombol 0 ditekan sebelum lewat settle
            continue
        pred = T.A.majority(list(S['top1f'][pakai]))
        r = dict(peserta=meta.get('peserta', '?'), sesi=meta.get('sesi', '?'), emosi=t, prediksi=pred,
                 benar=bool(pred == t), mulai_s=round(mulai, 2), lama_s=round(akhir - mulai, 2),
                 frame=int(pakai.sum()), robot='', gerak='', waktu_gerak_s=None,
                 mulai_ke_deteksi_s=None, deteksi_ke_perintah_s=None, perintah_ke_robot_ms=None)
        if pakai_robot(x):
            batas = min(akhir + SISA_S, segmen[i + 1][2] if i + 1 < len(segmen) else float('inf'))
            g = [gg for gg in gerak if mulai <= gg['t'] < batas]
            if t == 'neutral':
                r['robot'] = 'salah' if g else 'sesuai'
            else:
                r['robot'] = 'diam' if not g else ('sesuai' if g[0]['emosi'] == t else 'salah')
            if g:
                g0 = g[0]
                r['gerak'] = g0['emosi']
                r['waktu_gerak_s'] = round(g0['t'] - mulai, 2)
                t_det = waktu_terdeteksi(S['t'], kand, g0['t'], g0['emosi'])
                if t_det is not None:
                    r['mulai_ke_deteksi_s'] = round(max(t_det - mulai, 0.0), 2)
                    r['deteksi_ke_perintah_s'] = round(g0['t'] - t_det, 2)
                lama = g0['dur']
                if lama is None and g0['emosi'] in nominal:
                    lama = nominal[g0['emosi']][1 if g0['status'] == 'dry_run_done' else 0]
                if g0['ms'] is not None and lama is not None:
                    r['perintah_ke_robot_ms'] = round(max(g0['ms'] - 1000 * lama, 0.0) / 2, 1)
        out.append(r)
    return out


def urut_peserta(ps):
    return sorted(ps, key=lambda p: (len(p), p))


def tabel_emosi(semua, judul_nomor):
    """Baris tabel: emosi x subjek, isi 'benar/percobaan'."""
    peserta = urut_peserta({r['peserta'] for r in semua})
    hit = defaultdict(lambda: [0, 0])
    for r in semua:
        for k in ((r['emosi'], r['peserta']), (r['emosi'], '*'), ('*', r['peserta']), ('*', '*')):
            hit[k][0] += int(r['benar'])
            hit[k][1] += 1

    def sel(k):
        b, n = hit.get(k, (0, 0))
        return f'{b}/{n}' if n else '-'

    def akur(k):
        b, n = hit.get(k, (0, 0))
        return T.pct(b / n) if n else '-'

    header = ['Emosi Diperagakan'] + peserta + ['Total', 'Akurasi']
    rows = [[nama(e)] + [sel((e, p)) for p in peserta] + [sel((e, '*')), akur((e, '*'))] for e in URUT]
    rows.append(['Jumlah benar'] + [sel(('*', p)) for p in peserta] + [sel(('*', '*')), akur(('*', '*'))])
    rows.append(['Akurasi subjek'] + [akur(('*', p)) for p in peserta] + ['', ''])
    return header, rows, peserta, hit


def tabel_robot(semua):
    """Baris tabel respons robot per subjek (hanya percobaan dengan robot)."""
    rr = [r for r in semua if r['robot']]
    peserta = urut_peserta({r['peserta'] for r in rr})
    header = ['Subjek', 'Percobaan', 'Emosi Dikenali Benar', 'Respons Robot Sesuai',
              'Gerakan Salah', 'Robot Diam (Emosi ≠ Netral)']
    rows = []
    for p in peserta + ['Total']:
        x = rr if p == 'Total' else [r for r in rr if r['peserta'] == p]
        n = len(x)
        rows.append([p, n,
                     f'{sum(r["benar"] for r in x)} ({T.pct(sum(r["benar"] for r in x) / n)})',
                     f'{sum(r["robot"] == "sesuai" for r in x)} ({T.pct(sum(r["robot"] == "sesuai" for r in x) / n)})',
                     sum(r['robot'] == 'salah' for r in x),
                     sum(r['robot'] == 'diam' for r in x)])
    return header, rows


def tabel_waktu(semua):
    """Waktu respons robot per subjek: rata-rata dari gerakan yang dijalankan."""
    rr = [r for r in semua if r['gerak']]
    peserta = urut_peserta({r['peserta'] for r in rr})
    header = ['Subjek', 'Gerakan Dijalankan', 'Mulai Peragaan → Terdeteksi', 'Terdeteksi → Perintah',
              'Perintah → Robot Bergerak', 'Terdeteksi → Robot Bergerak']
    rows = []

    def rata(v):
        v = [a for a in v if a is not None]
        return float(np.mean(v)) if v else None

    for p in peserta + ['Total']:
        x = rr if p == 'Total' else [r for r in rr if r['peserta'] == p]
        a = rata([r['mulai_ke_deteksi_s'] for r in x])
        b = rata([r['deteksi_ke_perintah_s'] for r in x])
        c = rata([r['perintah_ke_robot_ms'] for r in x])
        tot = b + c / 1000 if b is not None and c is not None else None
        rows.append([p, len(x),
                     f'{T.num(a, 2)} s' if a is not None else '-',
                     f'{T.num(b, 2)} s' if b is not None else '-',
                     f'{T.num(c, 0)} ms' if c is not None else '-',
                     f'{T.num(tot, 2)} s' if tot is not None else '-'])
    return header, rows


def catatan_kesalahan(semua):
    """'P01: Takut→Terkejut (2), Jijik→Marah' untuk paragraf pembahasan."""
    baris = []
    for p in urut_peserta({r['peserta'] for r in semua}):
        c = Counter((r['emosi'], r['prediksi']) for r in semua if r['peserta'] == p and not r['benar'])
        if c:
            isi = ', '.join(f'{nama(a)}→{nama(b) if b else "-"}' + (f' ({n})' if n > 1 else '')
                            for (a, b), n in c.most_common())
            baris.append(f'  {p}: {isi}')
        else:
            baris.append(f'  {p}: semua percobaan benar')
    return baris


def robot_per_emosi(semua):
    rr = [r for r in semua if r['robot']]
    if not rr:
        return []
    isi = []
    for e in URUT:
        x = [r for r in rr if r['emosi'] == e]
        if x:
            isi.append(f'{nama(e)} {sum(r["robot"] == "sesuai" for r in x)}/{len(x)}')
    salah = Counter((r['emosi'], r['gerak']) for r in rr if r['robot'] == 'salah')
    out = ['Respons robot sesuai per emosi: ' + ', '.join(isi) + '.']
    if salah:
        out.append('Gerakan salah: ' + ', '.join(
            f'{nama(a)} digerakkan sebagai {nama(b)}' + (f' ({n})' if n > 1 else '') for (a, b), n in salah.most_common()) + '.')
    return out


def simpan_percobaan(nama_berkas, semua):
    header = ['peserta', 'sesi', 'emosi', 'prediksi', 'benar', 'robot', 'gerak', 'waktu_gerak_s',
              'mulai_ke_deteksi_s', 'deteksi_ke_perintah_s', 'perintah_ke_robot_ms', 'mulai_s', 'lama_s', 'frame']
    rows = [[r['peserta'], r['sesi'], nama(r['emosi']), nama(r['prediksi']), 'ya' if r['benar'] else 'tidak',
             r['robot'] or '-', nama(r['gerak']) if r['gerak'] else '-',
             '-' if r['waktu_gerak_s'] is None else T.num(r['waktu_gerak_s'], 2),
             '-' if r['mulai_ke_deteksi_s'] is None else T.num(r['mulai_ke_deteksi_s'], 2),
             '-' if r['deteksi_ke_perintah_s'] is None else T.num(r['deteksi_ke_perintah_s'], 2),
             '-' if r['perintah_ke_robot_ms'] is None else T.num(r['perintah_ke_robot_ms'], 1),
             T.num(r['mulai_s'], 1), T.num(r['lama_s'], 1), r['frame']] for r in semua]
    T.HASIL_DIR.mkdir(exist_ok=True)
    with open(T.HASIL_DIR / f'{nama_berkas}.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f'Rincian tiap percobaan: {T.HASIL_DIR / (nama_berkas + ".csv")}')


def buat_tabel(ss, sumber, nama_berkas, settle):
    semua = []
    for x in ss:
        semua += percobaan(x, settle)
    if not semua:
        print('\nLog ditemukan, tetapi belum ada percobaan emosi tunggal yang berlabel (tombol 1-7).')
        return None
    header, rows, peserta, hit = tabel_emosi(semua, NOMOR)
    sesi_per = defaultdict(set)
    for r in semua:
        sesi_per[r['peserta']].add(r['sesi'])
    b, n = hit[('*', '*')]
    akur = {p: hit[('*', p)][0] / hit[('*', p)][1] for p in peserta}
    tinggi, rendah = max(akur, key=akur.get), min(akur, key=akur.get)
    per_emo = {e: hit[(e, '*')][0] / hit[(e, '*')][1] for e in URUT if hit.get((e, '*'), (0, 0))[1]}
    catatan = [
        f'Sumber: {sumber}; {len(peserta)} subjek, {n} percobaan emosi tunggal; '
        f'{T.num(settle, 0)} detik pertama tiap percobaan tidak dihitung.',
        'Sesi per subjek: ' + '; '.join(f'{p} {", ".join(sorted(sesi_per[p]))}' for p in peserta) + '.',
        'Isi sel = percobaan benar / jumlah percobaan. Benar = emosi teratas fusi yang paling sering '
        'muncul selama percobaan sama dengan emosi yang diperagakan.',
        f'Akurasi seluruh subjek {T.pct(b / n)}; tertinggi {tinggi} ({T.pct(akur[tinggi])}), '
        f'terendah {rendah} ({T.pct(akur[rendah])}).',
    ]
    if per_emo:
        mudah, sulit = max(per_emo, key=per_emo.get), min(per_emo, key=per_emo.get)
        catatan.append(f'Emosi paling mudah dikenali: {nama(mudah)} ({T.pct(per_emo[mudah])}); '
                       f'paling sulit: {nama(sulit)} ({T.pct(per_emo[sulit])}).')
    catatan += ['Kesalahan per subjek (diperagakan→dikenali):'] + catatan_kesalahan(semua)

    judul = f'Tabel {NOMOR} Hasil Uji Emosi per Subjek'
    T.cetak_tabel(judul, header, rows, [''] + catatan)
    T.simpan(nama_berkas, judul, header, rows, catatan)

    if any(r['robot'] for r in semua):
        h2, r2 = tabel_robot(semua)
        tanpa = sorted({f'{r["peserta"]} {r["sesi"]}' for r in semua if not r['robot']})
        c2 = robot_per_emosi(semua) + [
            'Respons robot sesuai = robot menjalankan gerakan emosi yang diperagakan, atau diam saat Netral.',
            'Kesesuaian gerakan fisik dicocokkan dengan catatan operator di lembar pengujian.']
        if tanpa:
            c2.append(f'Log tanpa robot tidak ikut tabel ini: {", ".join(tanpa)}.')
        j2 = f'Tabel {NOMOR}b Respons Gerakan Robot per Subjek'
        T.cetak_tabel(j2, h2, r2, [''] + c2)
        T.simpan(nama_berkas + '_robot', j2, h2, r2, c2)

        h3, r3 = tabel_waktu(semua)
        c3 = ['Rata-rata dari semua gerakan yang dijalankan robot (sesuai maupun salah).',
              'Terdeteksi = awal rangkaian frame yang memicu gerakan (wajah terdeteksi, keputusan tunggal/majemuk, '
              'keyakinan >= batas, emosi sama). Terdeteksi → perintah memuat syarat emosi stabil 1,5 detik.',
              'Perintah → robot bergerak = setengah dari waktu bolak-balik HTTP dikurangi lama gerakan di robot '
              '(perkiraan waktu kirim lewat LAN; jam laptop dan robot tidak disamakan).',
              'Mulai peragaan → terdeteksi dihitung dari tombol emosi ditekan; 0 bila ekspresi sudah terdeteksi '
              'sebelum tombol ditekan.']
        j3 = f'Tabel {NOMOR}c Waktu Respons Gerakan Robot'
        T.cetak_tabel(j3, h3, r3, [''] + c3)
        T.simpan(nama_berkas + '_waktu_robot', j3, h3, r3, c3)
    simpan_percobaan(nama_berkas + '_percobaan', semua)
    return semua


def hitung(log_dir, a):
    ss = T.muat(log_dir, 'S9')
    if not ss:
        print(f'\nBelum ada log S9 di {log_dir}. Jalankan sesi S9 dulu, '
              'atau pilih "hitung_lama" untuk memakai log S1-S5 yang sudah ada.')
        return
    buat_tabel(ss, 'sesi S9 (uji per subjek dengan gerakan robot)', 'tabel_subjek', T.SESI['S9']['settle'])


def hitung_lama(a):
    T._DIPAKAI.clear()
    ss = []
    for k in SESI_LAMA:
        ss += [x for x in T.muat(T.LOG_DIR, k) if x['meta'].get('mode', 'fusi') == 'fusi']
    if not ss:
        print(f'\nBelum ada log S1-S5 di {T.LOG_DIR}.')
        return
    print('\nCatatan: log S1-S5 diambil pada kondisi berbeda (jarak, cahaya, bising) dan tiap emosi '
          'diperagakan 2 kali per sesi, jadi tabel ini gambaran awal. Tabel utama dari sesi S9.')
    buat_tabel(ss, 'sesi S1-S5 (kondisi berbeda per sesi, tanpa robot)', 'tabel_subjek_lama', 1.0)


if __name__ == '__main__':
    T.main(NOMOR, 'Hasil Uji Emosi per Subjek', ['S9'], hitung,
           tambahan={'hitung_lama': ('Hitung tabel per subjek dari log lama S1-S5 (tanpa robot)', hitung_lama)},
           keterangan='Sesi S9: tiap subjek memperagakan 7 emosi x 3 kali sambil robot menggerakkan kepala '
                      'sesuai emosi yang dikenali. Netral: robot diam.')
