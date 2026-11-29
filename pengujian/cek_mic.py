#!/usr/bin/env python3
"""
cek_mic.py - periksa mikrofon sebelum pengujian real-time

    python pengujian/cek_mic.py              daftar mikrofon, lalu uji 6 detik
    python pengujian/cek_mic.py --mic 2      langsung uji mikrofon nomor 2

Selama perekaman, ucapkan satu kalimat biasa (misalnya "Hari ini saya senang sekali")
dengan suara normal dari posisi peserta. Skrip menampilkan level suara, menilai apakah
mikrofon menangkap ucapan, dan (bila model tersedia) menampilkan tebakan model suara.
Mikrofon yang lolos uji bisa disimpan; skrip tabel_5_X.py lalu otomatis memberi
--mic <nomor> ke fusion_webcam.py.

Batas "bersuara" sama dengan fusion_webcam.py: rata-rata |sampel| per blok 0,1 detik > 0,001.
Pada pengujian 16 November, sesi S1 dan S6 seluruhnya di bawah batas itu (mikrofon tidak
menangkap apa pun), sehingga model suara terus menebak "Takut".
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MIC_JSON = HERE / 'mic.json'
SR, DETIK, BLOK = 16000, 6, 1600
LEVEL_BERSUARA = 0.001

try:
    sys.stdout.reconfigure(errors='replace')
except Exception:
    pass


def daftar(sd):
    bawaan = sd.default.device[0]
    host = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d['max_input_channels'] > 0:
            out.append((i, d['name'], host[d['hostapi']]['name'], i == bawaan))
    return out


def rekam(sd, device):
    levels = []
    data = []

    def cb(indata, frames, t, status):
        mono = indata[:, 0].astype(np.float32).copy()
        data.append(mono)
        levels.append(float(np.abs(mono).mean()))

    print(f'\nMerekam {DETIK} detik. Ucapkan satu kalimat dengan suara normal SEKARANG...')
    with sd.InputStream(device=device, samplerate=SR, channels=1, dtype='float32', blocksize=BLOK, callback=cb):
        t0 = time.time()
        while time.time() - t0 < DETIK:
            lv = levels[-1] if levels else 0.0
            bar = '#' * min(int(lv * 400), 40)
            print(f'\r  level {lv:8.5f} |{bar:<40}|', end='', flush=True)
            time.sleep(0.1)
    print()
    return np.array(levels), (np.concatenate(data) if data else np.zeros(0, np.float32))


def tebak(y):
    """Tebakan model suara untuk 3 detik terakhir yang paling keras (bila model dan librosa ada)."""
    model_path = ROOT / 'audio' / 'models' / 'best_audio_cnn.pt'
    if not model_path.exists():
        return None
    try:
        import torch
        import librosa
        spec = importlib.util.spec_from_file_location('common_root', ROOT / 'common.py')
        C = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(C)
        n = SR * 3
        if len(y) > n:                                   # pilih jendela 3 detik dengan energi terbesar
            e = np.convolve(np.abs(y), np.ones(n), 'valid')
            a = int(np.argmax(e[::BLOK])) * BLOK
            y = y[a:a + n]
        y = np.pad(y, (0, max(0, n - len(y))))
        mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=C.N_MFCC)
        model = C.load_audio_cnn(str(model_path), 'cpu')
        with torch.no_grad():
            p = torch.softmax(model(torch.tensor(mfcc[None, None].astype(np.float32))), 1).numpy()[0]
        urut = np.argsort(-p)[:3]
        return [(C.EMOTIONS_ID[C.EMOTIONS[i]], float(p[i])) for i in urut]
    except Exception as e:                               # model tidak wajib untuk cek mikrofon
        print(f'(tebakan model dilewati: {e})')
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mic', type=int, default=None, help='nomor mikrofon; kosong = pilih dari daftar')
    a = ap.parse_args()
    try:
        import sounddevice as sd
    except Exception as e:
        print(f'sounddevice tidak bisa dimuat ({e}). Pasang dengan: pip install sounddevice')
        return
    devs = daftar(sd)
    tersimpan = json.loads(MIC_JSON.read_text(encoding='utf-8')) if MIC_JSON.exists() else None
    print('Mikrofon yang terdeteksi:')
    for i, nama, host, bawaan in devs:
        tanda = '  <- bawaan Windows' if bawaan else ''
        if tersimpan and tersimpan.get('device') == i:
            tanda += '  <- tersimpan untuk pengujian'
        print(f'  {i:3d}. {nama} [{host}]{tanda}')
    dev = a.mic
    if dev is None:
        isi = input('\nNomor mikrofon yang diuji (Enter = bawaan Windows): ').strip()
        dev = int(isi) if isi.isdigit() else None

    while True:
        try:
            levels, y = rekam(sd, dev)
        except Exception as e:
            print(f'Mikrofon tidak bisa dibuka: {e}')
            return
        bersuara = float((levels > LEVEL_BERSUARA).mean()) if len(levels) else 0.0
        puncak = float(levels.max()) if len(levels) else 0.0
        print(f'Puncak level {puncak:.5f}; {100 * bersuara:.0f}% blok bersuara (batas {LEVEL_BERSUARA}).')
        if puncak <= LEVEL_BERSUARA:
            print('HASIL: TIDAK ADA SUARA. Kemungkinan mikrofon salah perangkat, dibisukan, atau diblokir.\n'
                  '  - Windows: Settings > Privacy & security > Microphone > izinkan "desktop apps".\n'
                  '  - Windows: Settings > System > Sound > Input: pilih mikrofon yang benar, cek bar bergerak\n'
                  '    dan volume input tidak 0.\n'
                  '  - Coba nomor mikrofon lain dari daftar di atas.')
            ok = False
        elif bersuara < 0.2:
            print('HASIL: SUARA TERLALU PELAN ATAU SINGKAT. Bicara lebih keras/dekat, atau naikkan volume input.')
            ok = False
        else:
            print('HASIL: MIKROFON MENANGKAP UCAPAN DENGAN BAIK.')
            ok = True
        t = tebak(y)
        if t:
            print('Tebakan model suara: ' + ', '.join(f'{n} {100 * p:.0f}%' for n, p in t))
        if input('\nUlangi uji? [y/N]: ').strip().lower() != 'y':
            break

    if ok and input('Simpan mikrofon ini untuk pengujian (skrip tabel memakai --mic otomatis)? [Y/n]: '
                    ).strip().lower() != 'n':
        idx = dev if dev is not None else sd.default.device[0]
        nama = next((n for i, n, _, _ in devs if i == idx), str(idx))
        MIC_JSON.write_text(json.dumps({'device': idx, 'nama': nama}, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Tersimpan di {MIC_JSON}: mikrofon {idx} ({nama}). Jalankan ulang cek_mic.py bila perangkat '
              'audio dicabut/dipasang, karena nomornya bisa berubah.')


if __name__ == '__main__':
    main()
