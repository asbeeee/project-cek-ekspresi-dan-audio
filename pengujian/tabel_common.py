"""
tabel_common.py - bagian bersama untuk skrip tabel_5_9.py s.d. tabel_5_14.py
Tugas Akhir - Hasbi Huda Maulaya (140910220045)

Tabel uji per subjek (tabel_subjek.py) juga memakai berkas ini, dengan sesi S9.

Setiap skrip tabel punya dua pekerjaan:
  jalankan  menyalakan fusion_webcam.py dengan pengaturan sesi yang benar
            (--sesi, --jarak, --cahaya, --mode, ...) sehingga log masuk ke
            log_pengujian/ dengan keterangan yang tepat
  hitung    membaca log_pengujian/ lalu mencetak isi tabel siap salin ke
            laporan, sekaligus menyimpannya ke hasil_tabel/tabel_5_X.md dan .csv

Berkas ini tidak dijalankan langsung.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import analyze_session as A  # noqa: E402

try:                                            # supaya simbol seperti ≥ dan – tidak membuat cetak gagal
    sys.stdout.reconfigure(errors='replace')
except Exception:
    pass

LOG_DIR = ROOT / 'log_pengujian'
COBA_DIR = ROOT / 'log_coba'
HASIL_DIR = ROOT / 'hasil_tabel'
ROBOT_URL = 'http://192.168.50.10:8080/stream?topic=/camera/image_raw&type=ros_compressed'
GERAK_URL = 'http://192.168.50.10:8093'           # robot/ainex_emotion_gesture (gerakan kepala per emosi)

KUNCI = ('Tombol label: 1 Marah, 2 Jijik, 3 Takut, 4 Senang, 5 Netral, 6 Sedih, 7 Terkejut, '
         '0 jeda. Tekan tombol saat peserta MULAI memperagakan, tahan sekitar 5 detik, lalu tekan 0.')
TUNGGAL_X2 = ('Peragaan: 7 emosi tunggal, masing-masing 2 kali (14 percobaan), wajah ke kamera '
              'sambil berbicara dengan intonasi emosi tersebut.')

# Rencana sesi sesuai Tabel 5.1 laporan.
SESI = {
    'S1': dict(jarak=0.5, cahaya='terang', bising='', mode='fusi', settle=1.0,
               kondisi='Terang (> 500 lux), jarak 0,5 m, ruang tenang', lux='> 500 lux',
               peragaan=[TUNGGAL_X2, KUNCI,
                         'Lalu 4 emosi majemuk masing-masing 1 kali: h Senang+Terkejut, j Marah+Jijik, '
                         'k Takut+Terkejut, l Marah+Sedih. Tekan 0 di antara percobaan.']),
    'S2': dict(jarak=1.0, cahaya='terang', bising='rendah', mode='fusi', settle=1.0, snr=True,
               kondisi='Terang, jarak 1,0 m, ruang tenang (SNR > 20 dB)', lux='> 500 lux',
               peragaan=[TUNGGAL_X2, KUNCI]),
    'S3': dict(jarak=1.5, cahaya='sedang', bising='', mode='fusi', settle=1.0,
               kondisi='Sedang (200–500 lux), jarak 1,5 m', lux='200–500 lux',
               peragaan=[TUNGGAL_X2, KUNCI, 'Bila wajah sering tidak terdeteksi pada 1,5 m, catat saja; '
                         'jangan mengubah --min_face di tengah pengujian.']),
    'S4': dict(jarak=1.0, cahaya='redup', bising='', mode='fusi', settle=1.0,
               kondisi='Redup (< 200 lux), jarak 1,0 m', lux='< 200 lux',
               peragaan=[TUNGGAL_X2, KUNCI]),
    'S5': dict(jarak=1.0, cahaya='terang', bising='sedang', mode='fusi', settle=1.0, snr=True,
               kondisi='Terang, jarak 1,0 m, suara latar diputar (SNR 10–20 dB)', lux='> 500 lux',
               peragaan=['Putar suara latar sebelum mulai dan ukur SNR-nya.', TUNGGAL_X2, KUNCI]),
    'S6': dict(jarak=1.0, cahaya='terang', bising='', mode='visual', settle=1.0,
               kondisi='Terang, jarak 1,0 m, visual saja (α = 1)', lux='> 500 lux',
               peragaan=[TUNGGAL_X2.replace(' sambil berbicara dengan intonasi emosi tersebut', ''), KUNCI]),
    'S7': dict(jarak=1.0, cahaya='terang', bising='', mode='audio', settle=2.0,
               kondisi='Terang, jarak 1,0 m, audio saja (α = 0)', lux='> 500 lux',
               peragaan=[TUNGGAL_X2, KUNCI.replace('sekitar 5 detik', 'sekitar 6 detik') +
                         ' Penyangga audio 3 detik, jadi tiap peragaan perlu lebih lama.']),
    'S8': dict(jarak=1.0, cahaya='terang', bising='', mode='fusi', settle=1.0,
               kondisi='Terang, jarak 1,0 m, minimal 30 menit; koneksi diputus sesaat; dikirim ke aplikasi web', lux='> 500 lux',
               aplikasi=True,
               peragaan=['Biarkan sistem berjalan MINIMAL 30 menit. Peserta sesekali memperagakan emosi '
                         '(boleh tanpa menekan tombol label). Hasil dikirim ke aplikasi web (--web_url).',
                         'Sekitar menit ke-15: putuskan koneksi sekitar 5 detik, lalu sambungkan lagi dan TEKAN m '
                         'tepat saat tersambung kembali. Dengan kamera robot: cabut kabel Ethernet robot. '
                         'Dengan webcam laptop: matikan Wi-Fi laptop atau server aplikasi.',
                         'Bila memungkinkan, cocokkan hasil di HP dengan di laptop pada sekitar 20 pergantian emosi '
                         'dan catat di lembar pencatatan (untuk baris kesesuaian di Tabel 5.14).',
                         'Tekan q setelah lewat 30 menit.']),
    'S9': dict(jarak=1.0, cahaya='terang', bising='', mode='fusi', settle=1.0, gerak=True,
               kondisi='Terang, jarak 1,0 m, ruang tenang; uji per subjek dengan gerakan robot', lux='> 500 lux',
               peragaan=['Peragaan: 7 emosi tunggal, masing-masing 3 kali (21 percobaan), urutan diacak '
                         '(mis. dari lembar pengujian). Wajah ke kamera sambil berbicara dengan intonasi emosi itu.',
                         KUNCI.replace('lalu tekan 0.', 'lalu tekan 0 dan tunggu robot selesai bergerak '
                                                       'sebelum percobaan berikutnya.'),
                         'Robot menggerakkan kepala satu kali untuk tiap emosi yang dikenali stabil sekitar '
                         '1,5 detik. Saat Netral robot seharusnya diam.',
                         'Catat di lembar pengujian bila gerakan robot terlihat tidak sesuai, walaupun log '
                         'mencatatnya sebagai terkirim.']),
}


# ----------------------------------------------------------------------
# format angka gaya Indonesia
def pct(x, nd=1):
    return '-' if x is None or not np.isfinite(x) else f'{100 * x:.{nd}f}%'.replace('.', ',')


def num(x, nd=1):
    return '-' if x is None or not np.isfinite(x) else f'{x:.{nd}f}'.replace('.', ',')


def ms(x, nd=0):
    return '-' if x is None or not np.isfinite(x) else f'{num(x, nd)} ms'


def status(v, target, higher=True):
    return A.status(v, target, higher)


# ----------------------------------------------------------------------
# log
def daftar_log(log_dir):
    """[(sesi, peserta, mode, path_csv)] dari *_meta.json di folder log."""
    out = []
    for m in sorted(Path(log_dir).glob('*_meta.json')):
        try:
            meta = json.loads(m.read_text(encoding='utf-8'))
        except Exception:
            continue
        csv_path = Path(str(m)[:-len('_meta.json')] + '.csv')
        if csv_path.exists():
            out.append((meta.get('sesi', '?'), meta.get('peserta', '?'), meta.get('mode', 'fusi'), csv_path))
    return out


def ringkas_log(log_dir, kode_sesi):
    """Peserta yang sudah punya log per sesi; log dari webcam laptop diberi tanda."""
    per = {}
    for m in sorted(Path(log_dir).glob('*_meta.json')):
        try:
            meta = json.loads(m.read_text(encoding='utf-8'))
        except Exception:
            continue
        if not Path(str(m)[:-len('_meta.json')] + '.csv').exists():
            continue
        tanda = '' if kamera_dari_meta(meta) == 'robot' else ' [laptop]'
        if Path(str(m)[:-len('_meta.json')] + '_kirim.csv').exists():
            tanda += ' [app]'
        per.setdefault(meta.get('sesi', '?'), set()).add(meta.get('peserta', '?') + tanda)
    baris = []
    for k in kode_sesi:
        ps = sorted(per.get(k, ()))
        baris.append(f'  {k}: ' + (f'{len(ps)} log ({", ".join(ps)})' if ps else 'belum ada log'))
    return '\n'.join(baris)


_DIPAKAI = {}                                   # path -> meta, sesi yang dibaca perhitungan terakhir


def kamera_dari_meta(meta):
    """'robot' bila log berasal dari aliran kamera robot, 'laptop' bila dari webcam laptop."""
    src = str(meta.get('sumber') or '')
    if src.startswith('http'):
        return 'robot'
    return 'laptop' if src else 'tidak tercatat'


def _baca(path):
    x = A.load_session(path)
    if x:
        _DIPAKAI[str(path)] = x
    return x


def muat(log_dir, kode):
    """Semua sesi berkode `kode` (mis. 'S1') dari semua peserta."""
    ss = []
    for s, _, _, path in daftar_log(log_dir):
        if s == kode:
            x = _baca(path)
            if x:
                ss.append(x)
    return ss


def muat_semua(log_dir):
    ss = []
    for _, _, _, path in daftar_log(log_dir):
        x = _baca(path)
        if x:
            ss.append(x)
    return ss


def peringatan_kamera():
    """Baris peringatan bila ada log yang tidak memakai kamera robot."""
    metas = [x['meta'] for x in _DIPAKAI.values()]
    lain = sorted(f'{m.get("peserta", "?")} {m.get("sesi", "?")} ({kamera_dari_meta(m)})'
                  for m in metas if kamera_dari_meta(m) != 'robot')
    if not lain:
        return []
    return [f'PERHATIAN: {len(lain)} log tidak memakai kamera robot: {", ".join(lain)}. '
            'Sebutkan di laporan atau ulangi sesinya dengan kamera robot.']


LEVEL_BERSUARA = 0.001          # sama dengan fusion_webcam.py dan cek_mic.py


def porsi_bersuara(x):
    """Porsi frame berlabel yang mikrofonnya menangkap suara (level > LEVEL_BERSUARA)."""
    S = x.get('S')
    if not S or 'level' not in S:
        return float('nan')
    lab = S['truth'] != ''
    lv = S['level'][lab]
    lv = lv[np.isfinite(lv)]
    return float((lv > LEVEL_BERSUARA).mean()) if len(lv) else float('nan')


def peringatan_mic(batas=0.2):
    """Peringatan untuk sesi yang memakai audio tetapi mikrofonnya hampir senyap saat peragaan."""
    buruk = []
    for x in _DIPAKAI.values():
        m = x['meta']
        if m.get('mode') == 'visual' or m.get('no_speech'):
            continue
        p = porsi_bersuara(x)
        if np.isfinite(p) and p < batas:
            buruk.append(f'{m.get("peserta", "?")} {m.get("sesi", "?")} ({100 * p:.0f}%)')
    if not buruk:
        return []
    return [f'PERHATIAN MIC: mikrofon hampir senyap saat peragaan pada {", ".join(sorted(buruk))} '
            '(porsi frame bersuara). Hasil audio dan penggabungan sesi itu tidak mewakili model; '
            'periksa dengan cek_mic.py lalu ulangi sesinya.']


def metrik(ss, settle):
    return A.metrics(A.concat(ss), ss, settle) if ss else None


def rerata_meta(ss, key):
    v = [float(s['meta'][key]) for s in ss if s['meta'].get(key) not in (None, '')]
    return float(np.mean(v)) if v else float('nan')


# ----------------------------------------------------------------------
# keluaran
def cetak_tabel(judul, header, rows, catatan=()):
    catatan = list(catatan) + peringatan_kamera() + peringatan_mic()
    w = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    garis = '-+-'.join('-' * x for x in w)
    print(f'\n{judul}\n' + '=' * len(judul))
    print(' | '.join(str(h).ljust(x) for h, x in zip(header, w)))
    print(garis)
    for r in rows:
        print(' | '.join(str(c).ljust(x) for c, x in zip(r, w)))
    for c in catatan:
        print(c)


def simpan(nama, judul, header, rows, catatan=(), data=None):
    catatan = list(catatan) + peringatan_kamera() + peringatan_mic()
    HASIL_DIR.mkdir(exist_ok=True)
    md = [f'# {judul}', '', '| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    md += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    if catatan:
        md += [''] + list(catatan)
    (HASIL_DIR / f'{nama}.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    with open(HASIL_DIR / f'{nama}.csv', 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)
    if data is not None:
        (HASIL_DIR / f'{nama}.json').write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str),
                                                encoding='utf-8')
    print(f'\nTersimpan: {HASIL_DIR / (nama + ".md")} (dan .csv)')


# ----------------------------------------------------------------------
# menjalankan sesi
def tanya(prompt, default=None, pola=None, angka=False, wajib=False):
    while True:
        isi = input(f'{prompt}{f" [{default}]" if default not in (None, "") else ""}: ').strip()
        if not isi:
            if default not in (None, ''):
                return default
            if not wajib:
                return None
            print('  wajib diisi')
            continue
        if angka:
            try:
                return float(isi.replace(',', '.'))
            except ValueError:
                print('  isi dengan angka, mis. 620 atau 23,5')
                continue
        if pola and not re.fullmatch(pola, isi, flags=re.I):
            print('  format tidak sesuai')
            continue
        return isi.upper() if pola else isi


_KAMERA_TERAKHIR = ['robot']


def pilih_kamera(a):
    """Kembalikan 'robot' atau 'laptop'. Dari --kamera bila diisi, kalau tidak ditanyakan."""
    if getattr(a, 'kamera', None):
        return a.kamera
    bawaan = '1' if _KAMERA_TERAKHIR[0] == 'robot' else '2'
    print('Sumber kamera:')
    print('  1. Kamera robot (aliran MJPEG dari 192.168.50.10)')
    print('  2. Webcam laptop')
    while True:
        p = input(f'Pilih [1/2] [{bawaan}]: ').strip() or bawaan
        if p in ('1', '2'):
            _KAMERA_TERAKHIR[0] = 'robot' if p == '1' else 'laptop'
            return _KAMERA_TERAKHIR[0]


_APP_TERAKHIR = {'url': None, 'room': 'demo-ta', 'key': None}


def pilih_aplikasi(kode, a):
    """(url, room, api_key) untuk --web_url, atau None bila hasil tidak dikirim ke aplikasi."""
    if getattr(a, 'web_url', None):
        return a.web_url, a.web_room or 'demo-ta', a.web_api_key
    if getattr(a, 'tanpa_aplikasi', False):
        return None
    saran = SESI[kode].get('aplikasi')
    print('Kirim hasil emosi ke aplikasi web (mobile_app.py)?' +
          ('  Disarankan untuk sesi ini.' if saran else ''))
    url = tanya('  URL server aplikasi (Enter = tidak dikirim)', default=_APP_TERAKHIR['url'])
    if not url:
        return None
    room = tanya('  Room', default=_APP_TERAKHIR['room'])
    key = tanya('  API key (Enter bila tidak ada)', default=_APP_TERAKHIR['key'])
    _APP_TERAKHIR.update(url=url, room=room, key=key)
    return url, room, key


_GERAK_TERAKHIR = {'url': GERAK_URL, 'token': None}


def pilih_gerak(kode, a):
    """(url, token) untuk --gesture_url, atau None bila robot tidak digerakkan."""
    if getattr(a, 'tanpa_gerak', False):
        return None
    url = getattr(a, 'gesture_url', None)
    if not url:
        if not SESI[kode].get('gerak'):
            return None
        print('Gerakkan kepala robot sesuai emosi? (emotion_gesture_node.py harus sudah jalan di robot)')
        url = tanya('  URL node gerakan (ketik - bila tanpa robot)', default=_GERAK_TERAKHIR['url'])
        if not url or url == '-':
            return None
    token = os.environ.get('AINEX_RESPONSE_TOKEN', '') or _GERAK_TERAKHIR['token'] or ''
    while len(token) < 16:
        token = tanya('  Token robot (sama dengan AINEX_RESPONSE_TOKEN di robot, minimal 16 karakter)',
                      wajib=True)
    _GERAK_TERAKHIR.update(url=url, token=token)
    return url, token


def jalankan(kode, a, extra=()):
    cfg = SESI[kode]
    log_dir = COBA_DIR if a.coba else LOG_DIR
    print(f'\n=== Sesi {kode}: {cfg["kondisi"]} ===')
    if a.coba:
        print('MODE COBA: log masuk ke log_coba/ dan tidak ikut dihitung di tabel.')
    kamera = pilih_kamera(a)
    if kamera == 'laptop' and not a.coba:
        print('Catatan: sesi ini memakai webcam laptop. Hasil hitung akan diberi tanda PERHATIAN karena '
              'rancangan pengujian memakai kamera robot.')
    peserta = (a.peserta or tanya('Kode peserta (mis. P01, jangan nama asli)', pola=r'P\d{2,}', wajib=True)).upper()
    sudah = [p for s, p, _, _ in daftar_log(log_dir) if s == kode and p == peserta]
    if sudah and input(f'{peserta} sudah punya log {kode}. Tetap jalankan lagi? [y/N]: ').strip().lower() != 'y':
        return
    lux = a.lux if a.lux is not None else tanya(f'Hasil lux meter (target {cfg["lux"]}; Enter bila belum diukur)',
                                                angka=True)
    snr = a.snr
    if cfg.get('snr') and snr is None:
        snr = tanya('SNR terukur dalam dB = tingkat suara ucapan dikurangi tingkat suara latar '
                    f'(target {"> 20" if cfg["bising"] == "rendah" else "10–20"} dB; Enter bila belum diukur)', angka=True)
    app = pilih_aplikasi(kode, a)
    gerak = pilih_gerak(kode, a)
    if SESI[kode].get('gerak') and not gerak and not a.coba:
        print('Catatan: sesi ini tanpa robot. Tabel tetap menghitung emosi per subjek, '
              'kolom gerakan robot akan kosong.')

    cmd = [sys.executable, str(ROOT / 'fusion_webcam.py')]
    if kamera == 'robot':
        cmd += ['--camera_url', a.camera_url or ROBOT_URL]
    else:
        cmd += ['--camera', str(getattr(a, 'camera_index', 0) or 0)]
    cmd += ['--peserta', peserta, '--sesi', kode, '--jarak', str(cfg['jarak']), '--cahaya', cfg['cahaya'],
            '--mode', cfg['mode'], '--settle', str(cfg['settle']), '--log-dir', str(log_dir)]
    if cfg['bising']:
        cmd += ['--bising', cfg['bising']]
    if lux is not None:
        cmd += ['--lux', str(lux)]
    if snr is not None:
        cmd += ['--snr', str(snr)]
    mic = None
    if (HERE / 'mic.json').exists() and not any(e == '--mic' for e in extra):
        try:
            mic = json.loads((HERE / 'mic.json').read_text(encoding='utf-8'))
            cmd += ['--mic', str(mic['device'])]
        except Exception:
            mic = None
    if app:
        cmd += ['--web_url', app[0], '--web_room', app[1]]
        if app[2]:
            cmd += ['--web_api_key', app[2]]
    env = None
    if gerak:
        cmd += ['--gesture_url', gerak[0]]
        env = dict(os.environ, AINEX_RESPONSE_TOKEN=gerak[1])    # token lewat env, tidak tercetak
    cmd += list(extra)

    if cfg['mode'] != 'visual':
        print(f'\nMikrofon: {mic["nama"]} (nomor {mic["device"]}, dari cek_mic.py)' if mic else
              '\nMikrofon: bawaan Windows. Belum dicek? Jalankan dulu: python pengujian\\cek_mic.py')
        print('Ucapkan satu kalimat dengan nada emosi pada SETIAP peragaan. Bila muncul kotak merah '
              '"MIC SENYAP", mikrofon tidak menangkap suara.')
    print('\nYang dilakukan selama sesi:')
    for i, p in enumerate(cfg['peragaan'], 1):
        print(f'  {i}. {p}')
    print('  Panel skor di pojok kanan atas bisa disembunyikan dengan tombol f. Tekan q untuk selesai.')
    print('\nPerintah:\n  ' + ' '.join(f'"{c}"' if ' ' in c or '&' in c else c for c in cmd))
    input('\nTekan Enter untuk mulai (Ctrl+C untuk batal)...')
    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
    print(f'\nSesi {kode} untuk {peserta} selesai dengan {"kamera robot" if kamera == "robot" else "webcam laptop"} '
          f'(kode keluar {r.returncode}).')


# ----------------------------------------------------------------------
def main(nomor, judul, kode_sesi, hitung, tambahan=None, keterangan=''):
    """
    nomor      '5.9'
    kode_sesi  sesi yang dijalankan dari skrip ini, mis. ['S1']
    hitung     fungsi(log_dir, a) yang mencetak dan menyimpan tabel
    tambahan   {'nama-perintah': (keterangan, fungsi(a))} untuk menu tambahan
    """
    tambahan = tambahan or {}
    ap = argparse.ArgumentParser(description=f'Tabel {nomor} {judul}. Tanpa argumen: menu interaktif.')
    sub = ap.add_subparsers(dest='perintah')
    if kode_sesi:
        j = sub.add_parser('jalankan', help='jalankan satu sesi pengujian')
        j.add_argument('sesi', nargs='?', choices=kode_sesi, help=f'pilihan: {", ".join(kode_sesi)}')
        j.add_argument('--peserta', help='kode peserta, mis. P01')
        j.add_argument('--lux', type=float)
        j.add_argument('--snr', type=float)
        j.add_argument('--kamera', choices=['robot', 'laptop'], help='sumber kamera; bila kosong ditanyakan')
        j.add_argument('--camera_index', type=int, default=0, help='nomor webcam laptop (bawaan 0)')
        j.add_argument('--coba', action='store_true', help='latihan: log ke log_coba/, tidak ikut dihitung')
        j.add_argument('--camera_url', help=f'alamat aliran kamera robot (bawaan: {ROBOT_URL})')
        j.add_argument('--web_url', help='kirim hasil ke aplikasi web (URL server aplikasi)')
        j.add_argument('--web_room', default='demo-ta')
        j.add_argument('--web_api_key', default=None)
        j.add_argument('--tanpa_aplikasi', action='store_true', help='jangan tanyakan pengiriman ke aplikasi')
        j.add_argument('--gesture_url', help=f'node gerakan robot (bawaan ditanyakan: {GERAK_URL})')
        j.add_argument('--tanpa_gerak', action='store_true', help='jangan gerakkan robot')
    h = sub.add_parser('hitung', help='hitung isi tabel dari log')
    h.add_argument('--log-dir', default=None, help='bawaan: log_pengujian di root repo')
    h.add_argument('--coba', action='store_true', help='hitung dari log_coba/')
    for nama, (ket, _) in tambahan.items():
        t = sub.add_parser(nama, help=ket)
        t.add_argument('--n', type=int, default=200)
    a, extra = ap.parse_known_args()

    def log_dir_dari(a):
        if getattr(a, 'log_dir', None):
            return Path(a.log_dir)
        return COBA_DIR if getattr(a, 'coba', False) else LOG_DIR

    if a.perintah == 'jalankan':
        kode = a.sesi or (kode_sesi[0] if len(kode_sesi) == 1 else
                          tanya(f'Sesi ({"/".join(kode_sesi)})', pola='|'.join(kode_sesi), wajib=True))
        return jalankan(kode, a, extra)
    def hitung_bersih(log_dir, a):
        _DIPAKAI.clear()
        return hitung(log_dir, a)

    if a.perintah == 'hitung':
        return hitung_bersih(log_dir_dari(a), a)
    if a.perintah in tambahan:
        return tambahan[a.perintah][1](a)

    # ---- menu interaktif ----
    while True:
        print(f'\n=== Tabel {nomor} {judul} ===')
        if keterangan:
            print(keterangan)
        if kode_sesi:
            print('Log yang sudah ada:\n' + ringkas_log(LOG_DIR, kode_sesi))
        pilihan = []
        for k in kode_sesi:
            pilihan.append((f'Jalankan sesi {k} ({SESI[k]["kondisi"]})', ('jalankan', k)))
        pilihan.append((f'Hitung isi Tabel {nomor} dari log', ('hitung', None)))
        if daftar_log(COBA_DIR):
            pilihan.append((f'Hitung isi Tabel {nomor} dari log coba (log_coba/)', ('hitung_coba', None)))
        for nama, (ket, _) in tambahan.items():
            pilihan.append((ket, (nama, None)))
        if kode_sesi:
            pilihan.append(('Latihan / coba (log ke log_coba/, tidak ikut dihitung)', ('coba', None)))
        pilihan.append(('Keluar', ('keluar', None)))
        for i, (ket, _) in enumerate(pilihan, 1):
            print(f'  {i}. {ket}')
        p = input(f'Pilih [1-{len(pilihan)}]: ').strip()
        if not p.isdigit() or not 1 <= int(p) <= len(pilihan):
            continue
        aksi, k = pilihan[int(p) - 1][1]
        ns = argparse.Namespace(peserta=None, lux=None, snr=None, coba=False, camera_url=None, log_dir=None, n=200,
                                kamera=None, camera_index=0, web_url=None, web_room=None, web_api_key=None,
                                tanpa_aplikasi=False, gesture_url=None, tanpa_gerak=False)
        try:
            if aksi == 'keluar':
                return
            if aksi == 'jalankan':
                jalankan(k, ns)
            elif aksi == 'coba':
                ns.coba = True
                k = kode_sesi[0] if len(kode_sesi) == 1 else tanya(f'Sesi ({"/".join(kode_sesi)})',
                                                                   pola='|'.join(kode_sesi), wajib=True)
                jalankan(k, ns)
            elif aksi == 'hitung':
                hitung_bersih(LOG_DIR, ns)
            elif aksi == 'hitung_coba':
                hitung_bersih(COBA_DIR, ns)
            else:
                tambahan[aksi][1](ns)
        except KeyboardInterrupt:
            print('\nDibatalkan.')
        input('\nTekan Enter untuk kembali ke menu...')
