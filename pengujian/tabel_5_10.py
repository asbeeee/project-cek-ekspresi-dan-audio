#!/usr/bin/env python3
"""
tabel_5_10.py - Tabel 5.10 Hasil Pengukuran Waktu Respons dan Laju Pemrosesan

    python pengujian/tabel_5_10.py                menu interaktif
    python pengujian/tabel_5_10.py ukur-luring    ukur waktu inferensi model (TIDAK perlu robot)
    python pengujian/tabel_5_10.py hitung

Tabel ini tidak punya sesi sendiri. Waktu respons dan FPS dihitung dari SEMUA log
sesi S1-S8 (waktu respons = frame diterima di laptop sampai hasil tampil). Dua baris
"luring" diisi oleh perintah ukur-luring, yang mengukur:
  * model wajah: satu kali YOLOv8n-cls.predict pada potongan wajah keabuan 224 x 224
  * model suara: ekstraksi MFCC + inferensi CNN untuk satu potongan 3 detik,
    sama persis dengan yang dilakukan AudioWorker di fusion_webcam.py
Lima pengukuran pertama dibuang sebagai pemanasan.
"""
import importlib.util
import json
import time

import numpy as np

import tabel_common as T

LURING = T.HASIL_DIR / 'waktu_luring.json'
VISUAL_MODEL = T.ROOT / 'webcam' / 'models' / 'gabungan_fer2013' / 'weights' / 'best.pt'
AUDIO_MODEL = T.ROOT / 'audio' / 'models' / 'best_audio_cnn.pt'
DATA_WAJAH = T.ROOT / 'webcam' / 'datasets' / 'combined' / 'test'
DATA_SUARA = [T.ROOT / 'audio' / 'datasets' / 'audio_emotion_spk' / 'test',
              T.ROOT / 'audio' / 'datasets' / 'audio_emotion' / 'test']


def ringkas(times):
    t = np.asarray(times, dtype=float)
    return dict(n=int(len(t)), rerata_ms=float(t.mean()), median_ms=float(np.median(t)),
                p95_ms=float(np.percentile(t, 95)), maks_ms=float(t.max()))


def ambil_merata(paths, n):
    paths = sorted(paths)
    if len(paths) <= n:
        return paths
    idx = np.linspace(0, len(paths) - 1, n).astype(int)
    return [paths[i] for i in idx]


def ukur_luring(a):
    n = getattr(a, 'n', 200) or 200
    hasil = {}
    import cv2
    import torch

    # ---- model wajah ----
    imgs = [p for ext in ('*.jpg', '*.jpeg', '*.png') for p in DATA_WAJAH.glob(f'*/{ext}')]
    if not imgs:
        print(f'Citra uji tidak ditemukan di {DATA_WAJAH}')
    else:
        from ultralytics import YOLO
        print(f'[wajah] memuat {VISUAL_MODEL.name} dan {min(n + 5, len(imgs))} citra uji...')
        model = YOLO(str(VISUAL_MODEL))
        times = []
        for i, p in enumerate(ambil_merata(imgs, n + 5)):
            im = cv2.imread(str(p))
            if im is None:
                continue
            im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)   # sama dengan sistem
            t = time.perf_counter()
            model.predict(im, imgsz=224, verbose=False)
            if i >= 5:
                times.append((time.perf_counter() - t) * 1000)
        hasil['wajah'] = ringkas(times)
        hasil['wajah']['keterangan'] = 'YOLOv8n-cls.predict 1 citra keabuan 224x224'
        print(f'[wajah] rata-rata {T.ms(hasil["wajah"]["rerata_ms"], 2)}')

    # ---- model suara ----
    spec = importlib.util.spec_from_file_location('common_root', T.ROOT / 'common.py')
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    import librosa
    folder = next((d for d in DATA_SUARA if d.exists()), None)
    wavs = list(folder.glob('*/*.wav')) if folder else []
    if not wavs:
        print('Berkas WAV uji tidak ditemukan.')
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'           # sama dengan pilih_device('auto')
        model = C.load_audio_cnn(str(AUDIO_MODEL), device)
        target = C.SR * C.DURATION
        print(f'[suara] memuat {AUDIO_MODEL.name} ({device}) dan {min(n + 5, len(wavs))} berkas...')
        times = []
        for i, p in enumerate(ambil_merata(wavs, n + 5)):
            y, _ = librosa.load(str(p), sr=C.SR)                         # baca berkas tidak ikut diukur
            y = np.pad(y, (0, target - len(y))) if len(y) < target else y[:target]
            y = y.astype(np.float32)
            t = time.perf_counter()
            mfcc = librosa.feature.mfcc(y=y, sr=C.SR, n_mfcc=C.N_MFCC)
            x = torch.tensor(mfcc.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                torch.softmax(model(x), dim=1).cpu().numpy()
            if i >= 5:
                times.append((time.perf_counter() - t) * 1000)
        hasil['suara'] = ringkas(times)
        hasil['suara']['keterangan'] = f'MFCC + CNN 1 potongan 3 s ({device})'
        print(f'[suara] rata-rata {T.ms(hasil["suara"]["rerata_ms"], 2)}')

    hasil['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    hasil['diukur'] = time.strftime('%Y-%m-%d %H:%M')
    T.HASIL_DIR.mkdir(exist_ok=True)
    LURING.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nTersimpan: {LURING}. Jalankan "hitung" untuk melihat Tabel 5.10 lengkap.')


def hitung(log_dir, a):
    ss = T.muat_semua(log_dir)
    luring = json.loads(LURING.read_text(encoding='utf-8')) if LURING.exists() else {}
    M = T.metrik(ss, 1.0) if ss else None
    if not ss:
        print(f'\nBelum ada log di {log_dir}; baris waktu respons dan FPS masih kosong.')
    g = (lambda k: M[k]) if M else (lambda k: float('nan'))
    lat_r, lat_p, lat_m, fps = g('latensi_rerata_ms'), g('latensi_p95_ms'), g('latensi_maks_ms'), g('fps_efektif')
    wj, sr = luring.get('wajah', {}), luring.get('suara', {})
    rows = [
        ['Waktu respons rata-rata', T.ms(lat_r), '≤ 300 ms', T.status(lat_r, 300, higher=False)],
        ['Waktu respons persentil ke-95', T.ms(lat_p), '≤ 300 ms', T.status(lat_p, 300, higher=False)],
        ['Waktu respons maksimum', T.ms(lat_m), '–', '–'],
        ['Laju pemrosesan visual', f'{T.num(fps)} FPS' if np.isfinite(fps) else '-', '≥ 20 FPS', T.status(fps, 20)],
        ['Waktu inferensi model wajah per citra (luring)', T.ms(wj.get('rerata_ms', float('nan')), 1), '–', '–'],
        ['Waktu ekstraksi MFCC dan inferensi model suara per potongan 3 detik (luring)',
         T.ms(sr.get('rerata_ms', float('nan')), 1), '–', '–'],
    ]
    catatan = []
    if M:
        sesi = sorted({s['meta']['sesi'] for s in ss})
        catatan += [f'Sumber waktu respons dan FPS: {len(ss)} log ({", ".join(sesi)}), '
                    f'{T.A.ribuan(M["frame"])} frame; {T.pct(M["porsi_latensi_maks_300ms"])} frame '
                    f'bertanggapan ≤ 300 ms; median {T.ms(M["latensi_median_ms"], 1)}.',
                    f'FPS terendah antarsesi: {T.num(min(T.metrik([s], 1.0)["fps_efektif"] for s in ss))} FPS. '
                    'FPS tidak bisa melebihi laju kamera sumbernya (aliran kamera robot sekitar 22 FPS).']
    if luring:
        catatan.append(f'Luring diukur {luring.get("diukur")} '
                       f'(GPU: {luring.get("gpu") or "tidak ada"}); wajah n={wj.get("n")}, '
                       f'p95 {T.ms(wj.get("p95_ms", float("nan")), 1)}; suara n={sr.get("n")}, '
                       f'p95 {T.ms(sr.get("p95_ms", float("nan")), 1)}.')
    else:
        catatan.append('Baris luring kosong: jalankan "python pengujian/tabel_5_10.py ukur-luring" dulu '
                       '(tidak perlu robot).')
    header = ['Ukuran', 'Hasil', 'Target', 'Status']
    judul = 'Tabel 5.10 Hasil Pengukuran Waktu Respons dan Laju Pemrosesan'
    T.cetak_tabel(judul, header, rows, [''] + catatan)
    T.simpan('tabel_5_10', judul, header, rows, catatan)


if __name__ == '__main__':
    T.main('5.10', 'Hasil Pengukuran Waktu Respons dan Laju Pemrosesan', [], hitung,
           tambahan={'ukur-luring': ('Ukur waktu inferensi model wajah dan suara (luring, tanpa robot)',
                                     ukur_luring)},
           keterangan='Tidak ada sesi khusus: waktu respons dan FPS diambil dari semua log S1–S8.')
