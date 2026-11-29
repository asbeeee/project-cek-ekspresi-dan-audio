#!/usr/bin/env python3
"""
eval_offline.py — Evaluasi luring sistem pengenalan emosi multimodal
Tugas Akhir — Hasbi Huda Maulaya (140910220045)

Mengisi BAB V Subbab 5.2.1–5.2.4 (dan ablasi untuk 5.2.7):
  * precision / recall / F1-score per kelas + confusion matrix model wajah dan suara
  * sapuan α yang DIPILIH PADA DATA VALIDASI, lalu dievaluasi sekali pada data uji
  * ablasi α = 1 (visual saja) dan α = 0 (audio saja)
  * sapuan τ: komposisi keputusan tunggal / majemuk / tidak yakin, akurasi keputusan
    tunggal, dan seberapa sering pasangan majemuk memuat label yang benar

Tiga langkah (langkah 1–2 butuh torch/ultralytics/librosa, langkah 3 hanya numpy,
scikit-learn, matplotlib):

  1) python eval_offline.py predict-visual --model best.pt --data D:/data_wajah --split val  --out pred/visual_val.csv
     python eval_offline.py predict-visual --model best.pt --data D:/data_wajah --split test --out pred/visual_test.csv

  2) python eval_offline.py predict-audio --model best_audio_cnn.pt --manifest split_penutur.csv --split val  --out pred/audio_val.csv
     python eval_offline.py predict-audio --model best_audio_cnn.pt --manifest split_penutur.csv --split test --out pred/audio_test.csv
       (alternatif: --data D:/data_suara  [folder per kelas]  atau  --features X_test.npy --labels y_test.npy)

  3) python eval_offline.py analyze --pred pred --out hasil_penutur --tag "audio per penutur"

Jalankan langkah 2–3 dua kali bila ingin hasil audio per berkas dan per penutur
(masing-masing dengan model dan pembagian datanya sendiri), simpan ke folder berbeda.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EMOTIONS, NAMES_ID, NEUTRAL, K, TYPE_SINGLE, TYPE_COMPOUND, TYPE_UNSURE,  # noqa: E402
                    norm_label, parse_class_order, reorder_probs, decide, pair_name,
                    mpl_style, plot_confusion, fmt_pct, fmt_num, INK, INK2, SERIES)

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
AUD_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}
SR, DURATION, N_MFCC = 16000, 3, 40


# ======================================================================
# Utilitas berkas
# ======================================================================
def resolve_split_dir(root, split):
    root = Path(root)
    if split and (root / split).is_dir():
        return root / split
    return root


def list_class_folder(root, exts):
    """root/<kelas>/*.ext -> [(path, idx_kelas)]; folder kelas yang tidak dikenal dilewati."""
    items, skipped = [], {}
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        c = norm_label(d.name)
        files = sorted(f for f in d.rglob('*') if f.suffix.lower() in exts)
        if c is None:
            skipped[d.name] = len(files)
            continue
        items += [(str(f), c) for f in files]
    if skipped:
        print(f'  [info] folder kelas dilewati (bukan 7 kelas): {skipped}')
    if not items:
        raise SystemExit(f'Tidak ada berkas di {root}. Struktur yang diharapkan: {root}/<kelas>/<berkas>')
    return items


def write_pred_csv(path, rows, extra_cols=()):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cols = ['path', 'label'] + list(extra_cols) + [f'p_{e}' for e in EMOTIONS]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r['path'], EMOTIONS[r['label']]] + [r.get(c, '') for c in extra_cols]
                       + [f'{v:.6f}' for v in r['p']])
    print(f'  -> {path}  ({len(rows)} baris)')


def load_pred_csv(path):
    y, P, spk, paths = [], [], [], []
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            c = norm_label(r['label'])
            if c is None:
                continue
            y.append(c)
            P.append([float(r[f'p_{e}']) for e in EMOTIONS])
            spk.append(r.get('speaker', ''))
            paths.append(r['path'])
    P = np.asarray(P, dtype=np.float64)
    s = P.sum(axis=1, keepdims=True)
    P = np.divide(P, s, out=np.full_like(P, 1.0 / K), where=s > 0)
    return dict(y=np.asarray(y, dtype=int), P=P, spk=np.asarray(spk), paths=paths, name=Path(path).stem)


def save_timing(out_csv, times_ms, what):
    if not times_ms:
        return
    t = np.asarray(times_ms)
    info = dict(keterangan=what, n=int(len(t)), rata2_ms=float(t.mean()), median_ms=float(np.median(t)),
                p95_ms=float(np.percentile(t, 95)), maks_ms=float(t.max()))
    p = Path(out_csv).with_suffix('.timing.json')
    p.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'  waktu {what}: rata-rata {info["rata2_ms"]:.1f} ms, p95 {info["p95_ms"]:.1f} ms  -> {p}')


# ======================================================================
# 1) Prediksi model wajah (YOLOv8n-cls)
# ======================================================================
def _read_image(path, gray):
    import cv2
    data = np.fromfile(path, dtype=np.uint8)          # aman untuk path Windows berspasi/unicode
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    if gray:                                          # samakan dengan pipeline: grayscale -> 3 kanal
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return img


def cmd_predict_visual(a):
    from ultralytics import YOLO
    root = resolve_split_dir(a.data, a.split)
    print(f'[visual] folder: {root}')
    items = list_class_folder(root, IMG_EXT)
    if a.limit:
        rng = np.random.default_rng(0)
        items = [items[i] for i in sorted(rng.choice(len(items), min(a.limit, len(items)), replace=False))]
    model = YOLO(a.model)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    m2e = [norm_label(names[i]) for i in range(len(names))]
    if len(m2e) != K or None in m2e or len(set(m2e)) != K:
        raise SystemExit(f'Nama kelas model tidak cocok dengan 7 kelas: {names}')
    print(f'  kelas model: {[names[i] for i in range(len(names))]}')

    rows, bad = [], 0
    t0 = time.perf_counter()
    for s in range(0, len(items), a.batch):
        chunk = items[s:s + a.batch]
        imgs, keep = [], []
        for p, c in chunk:
            im = _read_image(p, not a.no_grayscale)
            if im is None:
                bad += 1
                continue
            imgs.append(im)
            keep.append((p, c))
        if not imgs:
            continue
        res = model.predict(imgs, imgsz=a.imgsz, verbose=False, device=a.device)
        for (p, c), r in zip(keep, res):
            rows.append(dict(path=p, label=c, p=reorder_probs(r.probs.data.cpu().numpy(), m2e)))
        print(f'\r  {len(rows)}/{len(items)} citra', end='', flush=True)
    print(f'\n  selesai dalam {time.perf_counter() - t0:.1f} s; citra gagal dibaca: {bad}')
    write_pred_csv(a.out, rows)

    # waktu inferensi satu citra (tanpa batch) untuk Subbab 5.2.5
    if a.timing_samples:
        ims = [_read_image(p, not a.no_grayscale) for p, _ in items[:a.timing_samples + 5]]
        ims = [im for im in ims if im is not None]
        times = []
        for i, im in enumerate(ims):
            t = time.perf_counter()
            model.predict(im, imgsz=a.imgsz, verbose=False, device=a.device)
            if i >= 5:                                  # 5 pertama = pemanasan
                times.append((time.perf_counter() - t) * 1000)
        save_timing(a.out, times, f'inferensi YOLOv8n-cls 1 citra ({a.device})')


# ======================================================================
# 2) Prediksi model suara (CNN-MFCC)
# ======================================================================
try:                                                   # kelas di tingkat modul agar model yang disimpan utuh
    import torch.nn as _nn                             # (torch.save(model)) juga bisa dimuat

    class AudioCNN(_nn.Module):
        """Sama dengan fusion.py: 3 blok konvolusi 32/64/128 + BN + ReLU + MaxPool, GAP, FC64, FC7."""
        def __init__(self, n_classes=K):
            super().__init__()
            self.net = _nn.Sequential(
                _nn.Conv2d(1, 32, 3, padding=1), _nn.BatchNorm2d(32), _nn.ReLU(), _nn.MaxPool2d(2),
                _nn.Conv2d(32, 64, 3, padding=1), _nn.BatchNorm2d(64), _nn.ReLU(), _nn.MaxPool2d(2),
                _nn.Conv2d(64, 128, 3, padding=1), _nn.BatchNorm2d(128), _nn.ReLU(), _nn.MaxPool2d(2),
                _nn.AdaptiveAvgPool2d(1), _nn.Flatten(),
                _nn.Linear(128, 64), _nn.ReLU(), _nn.Dropout(0.3),
                _nn.Linear(64, n_classes))

        def forward(self, x):
            return self.net(x)
except ImportError:                                    # analyze tidak butuh torch
    AudioCNN = None


def build_audio_cnn(n_classes=K):
    return AudioCNN(n_classes)


def load_audio_model(path, device):
    import torch
    import __main__
    if not hasattr(__main__, 'AudioCNN'):              # model utuh yang dipickle dari skrip pelatihan
        __main__.AudioCNN = AudioCNN
    obj = torch.load(path, map_location=device, weights_only=False)
    if isinstance(obj, torch.nn.Module):
        return obj.to(device).eval()
    if isinstance(obj, dict):
        for k in ('model_state_dict', 'state_dict', 'model'):
            if k in obj and isinstance(obj[k], dict):
                obj = obj[k]
                break
    obj = {k.replace('module.', '', 1): v for k, v in obj.items()}
    if not any(k.startswith('net.') for k in obj):    # model disimpan tanpa prefiks 'net.'
        obj = {'net.' + k: v for k, v in obj.items()}
    m = build_audio_cnn()
    m.load_state_dict(obj)
    return m.to(device).eval()


def extract_mfcc(path, norm=False):
    """Identik dengan fusion.py: 16 kHz, potong/pad 3 s, 40 MFCC -> (40, 94)."""
    import librosa
    y, sr = librosa.load(path, sr=SR, mono=True)
    n = SR * DURATION
    y = np.pad(y, (0, n - len(y))) if len(y) < n else y[:n]
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    if norm:
        m = (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-8)
    return m.astype(np.float32)


def read_manifest(path, split, audio_root):
    """CSV dengan kolom path,label[,split][,speaker] (nama kolom fleksibel)."""
    alias = {'path': ('path', 'file', 'filepath', 'file_path', 'filename', 'audio', 'wav'),
             'label': ('label', 'emotion', 'class', 'kelas', 'emosi'),
             'split': ('split', 'set', 'subset', 'partition'),
             'speaker': ('speaker', 'actor', 'speaker_id', 'penutur')}
    base = Path(audio_root) if audio_root else Path(path).parent
    items, skipped = [], 0
    with open(path, newline='', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        low = {h.lower().strip(): h for h in rd.fieldnames}
        col = {k: next((low[x] for x in v if x in low), None) for k, v in alias.items()}
        if not col['path'] or not col['label']:
            raise SystemExit(f'Manifest butuh kolom path dan label. Kolom yang ada: {rd.fieldnames}')
        for r in rd:
            if split and col['split'] and r[col['split']].strip().lower() != split.lower():
                continue
            c = norm_label(r[col['label']])
            if c is None:
                skipped += 1
                continue
            p = Path(r[col['path']])
            p = p if p.is_absolute() else base / p
            items.append((str(p), c, r[col['speaker']] if col['speaker'] else ''))
    if split and not col['split']:
        print('  [peringatan] manifest tidak punya kolom split; semua baris dipakai')
    if skipped:
        print(f'  [info] {skipped} baris dilewati (label di luar 7 kelas)')
    return items


def cmd_predict_audio(a):
    import torch
    device = a.device
    model = load_audio_model(a.model, device)
    m2e = parse_class_order(a.audio_classes)
    rows = []

    def infer(X):
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32)
            if x.ndim == 3:
                x = x.unsqueeze(1)
            return torch.softmax(model(x.to(device)), dim=1).cpu().numpy()

    if a.features:
        X = np.load(a.features, allow_pickle=True)
        yl = np.load(a.labels, allow_pickle=True)
        ys = [norm_label(v) if not isinstance(v, (int, np.integer)) else m2e[int(v)] for v in yl]
        keep = [i for i, c in enumerate(ys) if c is not None]
        X = X[keep]
        print(f'[audio] fitur {X.shape} dari {a.features}')
        for s in range(0, len(X), a.batch):
            pr = infer(X[s:s + a.batch])
            for j, p in enumerate(pr):
                i = keep[s + j]
                rows.append(dict(path=f'{Path(a.features).name}#{i}', label=ys[i], speaker='',
                                 p=reorder_probs(p, m2e)))
        write_pred_csv(a.out, rows, extra_cols=('speaker',))
        return

    if a.manifest:
        items = read_manifest(a.manifest, a.split, a.audio_root)
    else:
        root = resolve_split_dir(a.data, a.split)
        items = [(p, c, '') for p, c in list_class_folder(root, AUD_EXT)]
    if a.limit:
        items = items[:a.limit]
    print(f'[audio] {len(items)} berkas')
    t0 = time.perf_counter()
    feats, meta, bad = [], [], 0
    for i, (p, c, spk) in enumerate(items):
        try:
            feats.append(extract_mfcc(p, a.mfcc_norm))
            meta.append((p, c, spk))
        except Exception as e:                           # berkas rusak / tidak ditemukan
            bad += 1
            if bad <= 5:
                print(f'\n  [gagal] {p}: {e}')
        if len(feats) == a.batch or (i == len(items) - 1 and feats):
            pr = infer(np.stack(feats))
            for (pp, cc, ss), p_ in zip(meta, pr):
                rows.append(dict(path=pp, label=cc, speaker=ss, p=reorder_probs(p_, m2e)))
            feats, meta = [], []
            print(f'\r  {len(rows)}/{len(items)} berkas', end='', flush=True)
    print(f'\n  selesai dalam {time.perf_counter() - t0:.1f} s; berkas gagal: {bad}')
    write_pred_csv(a.out, rows, extra_cols=('speaker',))

    if a.timing_samples and rows:
        times = []
        for i, (p, _, _) in enumerate(items[:a.timing_samples + 5]):
            try:
                t = time.perf_counter()
                infer(extract_mfcc(p, a.mfcc_norm)[None])
                if i >= 5:
                    times.append((time.perf_counter() - t) * 1000)
            except Exception:
                pass
        save_timing(a.out, times, f'MFCC + inferensi CNN 1 potongan 3 s ({device})')


# ======================================================================
# 3) Analisis
# ======================================================================
def class_report(y, yp):
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
    pr, rc, f1, sup = precision_recall_fscore_support(y, yp, labels=range(K), zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, yp, labels=range(K), average='macro', zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y, yp, labels=range(K), average='weighted', zero_division=0)
    return dict(acc=float(accuracy_score(y, yp)), per_class=[dict(kelas=NAMES_ID[i], precision=float(pr[i]),
                recall=float(rc[i]), f1=float(f1[i]), support=int(sup[i])) for i in range(K)],
                macro=dict(precision=float(mp), recall=float(mr), f1=float(mf)),
                weighted=dict(precision=float(wp), recall=float(wr), f1=float(wf)),
                n=int(len(y)), cm=confusion_matrix(y, yp, labels=range(K)).tolist())


def write_report_csv(rep, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['kelas', 'precision', 'recall', 'f1', 'support'])
        for r in rep['per_class']:
            w.writerow([r['kelas'], f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}", r['support']])
        w.writerow(['rata-rata makro', f"{rep['macro']['precision']:.4f}", f"{rep['macro']['recall']:.4f}",
                    f"{rep['macro']['f1']:.4f}", rep['n']])
        w.writerow(['rata-rata tertimbang', f"{rep['weighted']['precision']:.4f}",
                    f"{rep['weighted']['recall']:.4f}", f"{rep['weighted']['f1']:.4f}", rep['n']])
        w.writerow(['akurasi', '', '', f"{rep['acc']:.4f}", rep['n']])


def md_report_table(rep):
    def ribuan(n):
        return format(int(n), ',').replace(',', '.')
    s = ['| Kelas | Precision | Recall | F1-score | Jumlah data |', '|---|---|---|---|---|']
    for r in rep['per_class']:
        s.append(f"| {r['kelas']} | {fmt_num(r['precision'])} | {fmt_num(r['recall'])} | {fmt_num(r['f1'])} | "
                 f"{ribuan(r['support'])} |")
    m = rep['macro']
    s.append(f"| Rata-rata makro | {fmt_num(m['precision'])} | {fmt_num(m['recall'])} | {fmt_num(m['f1'])} | "
             f"{ribuan(rep['n'])} |")
    s.append(f"| Akurasi | | | {fmt_pct(rep['acc'])} | {ribuan(rep['n'])} |")
    return '\n'.join(s)


def make_pairs(yv, ya, seed):
    """
    Pasangan sintetis wajah–suara berlabel sama. Setiap sampel wajah dipasangkan dengan satu
    sampel suara berkelas sama; sampel suara diulang secara merata (oversampling) karena
    jumlahnya lebih sedikit. Mengembalikan indeks wajah, indeks suara, dan kelas yang hilang.
    """
    rng = np.random.default_rng(seed)
    iv, ia, missing = [], [], []
    for c in range(K):
        v = np.where(yv == c)[0]
        au = np.where(ya == c)[0]
        if len(v) == 0:
            continue
        if len(au) == 0:
            missing.append(c)
            continue
        reps = int(np.ceil(len(v) / len(au)))
        pool = np.concatenate([rng.permutation(au) for _ in range(reps)])[:len(v)]
        iv.append(v)
        ia.append(pool)
    return np.concatenate(iv), np.concatenate(ia), missing


def fusion_sweep(V, A, alphas, seeds):
    from sklearn.metrics import f1_score
    acc = np.zeros((len(seeds), len(alphas)))
    f1 = np.zeros_like(acc)
    for si, s in enumerate(seeds):
        iv, ia, _ = make_pairs(V['y'], A['y'], s)
        y = V['y'][iv]
        Pv, Pa = V['P'][iv], A['P'][ia]
        for ai, al in enumerate(alphas):
            yp = np.argmax(al * Pv + (1 - al) * Pa, axis=1)
            acc[si, ai] = (yp == y).mean()
            f1[si, ai] = f1_score(y, yp, labels=range(K), average='macro', zero_division=0)
    return acc, f1


def fused(V, A, alpha, seed):
    iv, ia, _ = make_pairs(V['y'], A['y'], seed)
    return V['y'][iv], alpha * V['P'][iv] + (1 - alpha) * A['P'][ia]


def decision_stats(y, P, tau, tau_conf, neutral_rule=True):
    d = decide(P, tau, tau_conf, neutral_rule)
    t = d['type']
    n = len(y)
    sg, cp, un = t == TYPE_SINGLE, t == TYPE_COMPOUND, t == TYPE_UNSURE
    in_top2 = (d['t1'] == y) | (d['t2'] == y)

    def m(mask, val):
        return float(val[mask].mean()) if mask.any() else float('nan')
    lenient = (sg & (d['t1'] == y)) | (cp & in_top2) | (un & (y == NEUTRAL))
    return dict(tau=tau, tau_conf=tau_conf, n=n,
                porsi_tunggal=float(sg.mean()), porsi_majemuk=float(cp.mean()), porsi_tidak_yakin=float(un.mean()),
                akurasi_top1_semua=float((d['t1'] == y).mean()),
                akurasi_tunggal=m(sg, d['t1'] == y),
                akurasi_top1_pada_majemuk=m(cp, d['t1'] == y),
                majemuk_memuat_label_benar=m(cp, in_top2),
                tidak_yakin_berlabel_netral=m(un, y == NEUTRAL),
                akurasi_tampilan_longgar=float(lenient.mean()))


def mean_stats(list_of_stats):
    import warnings
    warnings.filterwarnings('ignore', message='Mean of empty slice')
    keys = [k for k in list_of_stats[0] if k not in ('tau', 'tau_conf', 'n')]
    out = dict(tau=list_of_stats[0]['tau'], tau_conf=list_of_stats[0]['tau_conf'], n=list_of_stats[0]['n'])
    for k in keys:
        out[k] = float(np.nanmean([s[k] for s in list_of_stats]))
    return out


def write_rows_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})


def _comma_axis(ax, x=True, y=False, nd=1):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f'{v:.{nd}f}'.replace('.', ','))
    if x:
        ax.xaxis.set_major_formatter(f)
    if y:
        ax.yaxis.set_major_formatter(f)


def plot_alpha(alphas, acc_val, acc_test, a_star, path, tag):
    plt = mpl_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.set_axisbelow(True)
    for acc, lab, col, ls, mk in ((acc_val, 'Validasi (dasar pemilihan α)', SERIES[1], '--', 's'),
                                  (acc_test, 'Uji', SERIES[0], '-', 'o')):
        mu, sd = acc.mean(0) * 100, acc.std(0) * 100
        ax.fill_between(alphas, mu - sd, mu + sd, color=col, alpha=0.15, linewidth=0)
        ax.plot(alphas, mu, color=col, linewidth=2, linestyle=ls, marker=mk, markersize=4.5, label=lab)
    ax.axvline(a_star, color=INK2, linewidth=1, linestyle=':')
    ax.text(a_star, 1.01, f' α dipilih = {a_star:.2f}'.replace('.', ','), transform=ax.get_xaxis_transform(),
            ha='center', va='bottom', color=INK, fontsize=9)
    ax.set_xlabel('α (bobot modalitas visual)')
    ax.set_ylabel('Akurasi (%)')
    ax.set_xlim(-0.03, 1.03)
    _comma_axis(ax)
    ax.set_title(f'Sapuan α hasil penggabungan ({tag})', fontsize=11, loc='left', pad=18)
    ax.legend(loc='lower right')
    fig.savefig(path)
    plt.close(fig)


def plot_tau(rows, path, tag):
    plt = mpl_style()
    taus = [r['tau'] for r in rows]
    x = np.arange(len(taus))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    a1.set_axisbelow(True)
    a2.set_axisbelow(True)
    bottoms = np.zeros(len(rows))
    for key, lab, col in (('porsi_tunggal', 'Tunggal', SERIES[0]), ('porsi_majemuk', 'Majemuk', SERIES[1]),
                          ('porsi_tidak_yakin', 'Tidak yakin', '#a3a29c')):
        v = np.array([r[key] for r in rows]) * 100
        a1.bar(x, v, bottom=bottoms, color=col, width=0.62, label=lab, edgecolor='white', linewidth=1.5)
        bottoms += v
    a1.set_xticks(x, [fmt_num(t) for t in taus])
    a1.set_xlabel('τ (ambang selisih)')
    a1.set_ylabel('Porsi keputusan (%)')
    a1.set_ylim(0, 100)
    a1.set_title('Komposisi keputusan', fontsize=11, loc='left')
    a1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
    a1.grid(axis='x', visible=False)
    for key, lab, col in (('akurasi_tunggal', 'Akurasi keputusan tunggal', SERIES[0]),
                          ('majemuk_memuat_label_benar', 'Majemuk memuat label benar', SERIES[1]),
                          ('akurasi_top1_pada_majemuk', 'Top-1 benar saat majemuk', SERIES[2])):
        v = np.array([r[key] for r in rows]) * 100
        a2.plot(x, v, color=col, linewidth=2, marker='o', markersize=5, label=lab)
    a2.set_xticks(x, [fmt_num(t) for t in taus])
    a2.set_xlabel('τ (ambang selisih)')
    a2.set_ylabel('Persentase (%)')
    a2.set_ylim(0, 100)
    a2.set_title('Ketepatan per jenis keputusan', fontsize=11, loc='left')
    a2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    fig.suptitle(f'Sapuan τ ({tag})', x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cmd_analyze(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = Path(a.pred) if a.pred else None

    def pick(explicit, name):
        if explicit:
            return explicit
        if pred and (pred / f'{name}.csv').exists():
            return str(pred / f'{name}.csv')
        return None
    files = {k: pick(getattr(a, k), k) for k in ('visual_val', 'visual_test', 'audio_val', 'audio_test')}
    data = {k: load_pred_csv(v) for k, v in files.items() if v}
    if not data:
        raise SystemExit('Tidak ada berkas prediksi. Isi --pred atau --visual-test / --audio-test, dst.')
    print('Berkas prediksi:', {k: f'{v} ({len(data[k]["y"])} baris)' for k, v in files.items() if v})
    summary = dict(tag=a.tag, berkas={k: v for k, v in files.items() if v})
    md = [f'# Ringkasan evaluasi luring — {a.tag}', '',
          'Angka di bawah dihitung ulang dari berkas prediksi. Salin tabel yang diperlukan ke BAB V.', '']

    # ---------- 5.2.1 / 5.2.2: per modalitas ----------
    judul = {'visual_test': ('5.2.1', 'Model wajah (YOLOv8n-cls), data uji'),
             'audio_test': ('5.2.2', f'Model suara (CNN-MFCC), data uji — {a.tag}'),
             'visual_val': (None, 'Model wajah, data validasi'),
             'audio_val': (None, 'Model suara, data validasi')}
    summary['per_modalitas'] = {}
    for k in ('visual_test', 'audio_test', 'visual_val', 'audio_val'):
        if k not in data:
            continue
        D = data[k]
        rep = class_report(D['y'], D['P'].argmax(1))
        summary['per_modalitas'][k] = {kk: vv for kk, vv in rep.items() if kk != 'cm'} | {'cm': rep['cm']}
        write_report_csv(rep, out / f'laporan_{k}.csv')
        sub, t = judul[k]
        if k.endswith('test'):
            plot_confusion(rep['cm'], f'Confusion matrix — {t}', out / f'cm_{k}.png')
            md += [f'## {sub} {t}', '', md_report_table(rep), '',
                   f'Gambar: `cm_{k}.png`. Kelas dengan F1 terendah: '
                   f'{min(rep["per_class"], key=lambda r: r["f1"])["kelas"]}.', '']
        print(f'  {k}: akurasi {rep["acc"]:.4f}, F1 makro {rep["macro"]["f1"]:.4f} (n={rep["n"]})')

    # ---------- 5.2.3: fusi ----------
    seeds = list(range(a.seeds))
    alphas = np.round(np.arange(0, 1 + 1e-9, a.alpha_step), 4)
    have_fusion = all(k in data for k in ('visual_val', 'visual_test', 'audio_val', 'audio_test'))
    a_star = None
    if have_fusion:
        for split in ('val', 'test'):
            _, _, miss = make_pairs(data[f'visual_{split}']['y'], data[f'audio_{split}']['y'], 0)
            if miss:
                print(f'  [peringatan] data audio {split} tidak punya kelas {[NAMES_ID[c] for c in miss]}; '
                      f'sampel wajah kelas tersebut tidak dipasangkan')
        acc_v, f1_v = fusion_sweep(data['visual_val'], data['audio_val'], alphas, seeds)
        acc_t, f1_t = fusion_sweep(data['visual_test'], data['audio_test'], alphas, seeds)
        mv, fv = acc_v.mean(0), f1_v.mean(0)
        best = np.flatnonzero(np.isclose(mv, mv.max(), atol=1e-12))
        best = best[np.argmax(fv[best])] if len(best) > 1 else best[0]
        a_star = float(alphas[best])
        i_tb = int(np.argmax(acc_t.mean(0)))
        rows = [dict(alpha=float(al), akurasi_validasi=float(mv[i]), sd_validasi=float(acc_v.std(0)[i]),
                     f1_makro_validasi=float(fv[i]), akurasi_uji=float(acc_t.mean(0)[i]),
                     sd_uji=float(acc_t.std(0)[i]), f1_makro_uji=float(f1_t.mean(0)[i]))
                for i, al in enumerate(alphas)]
        write_rows_csv(out / 'sapuan_alpha.csv', rows)
        plot_alpha(alphas, acc_v, acc_t, a_star, out / 'sapuan_alpha.png', a.tag)

        def at(al):
            i = int(np.argmin(np.abs(alphas - al)))
            return float(acc_t.mean(0)[i]), float(acc_t.std(0)[i]), float(f1_t.mean(0)[i])
        abl = [('Visual saja', 1.0), ('Audio saja', 0.0), ('Purwarupa (α tetap)', a.alpha_proto),
               ('Penggabungan, α dipilih pada validasi', a_star)]
        summary['fusi'] = dict(alpha_validasi=a_star, seeds=len(seeds),
                               uji={lab: dict(alpha=al, akurasi=at(al)[0], sd=at(al)[1], f1_makro=at(al)[2])
                                    for lab, al in abl},
                               alpha_terbaik_di_uji=float(alphas[i_tb]), akurasi_terbaik_di_uji=float(acc_t.mean(0)[i_tb]))
        y0, P0 = fused(data['visual_test'], data['audio_test'], a_star, 0)
        rep_f = class_report(y0, P0.argmax(1))
        write_report_csv(rep_f, out / 'laporan_fusi_test.csv')
        plot_confusion(rep_f['cm'], f'Confusion matrix — penggabungan α = {a_star:.2f} ({a.tag})'.replace('.', ','),
                       out / 'cm_fusi_test.png')
        n_au = len(np.unique(make_pairs(data['visual_test']['y'], data['audio_test']['y'], 0)[1]))
        summary['fusi']['pasangan_uji'] = dict(n_pasangan=int(len(y0)), n_audio_unik=n_au,
                                              faktor_ulang=float(len(y0) / max(n_au, 1)))
        md += [f'## 5.2.3 Penggabungan modalitas — {a.tag}', '',
               f'α dipilih pada **data validasi**: α = {fmt_num(a_star)} (akurasi validasi {fmt_pct(mv[best])}). '
               f'Nilai α ini kemudian dipakai sekali pada data uji. Hasil adalah rata-rata {len(seeds)} kali '
               f'pemasangan acak (± simpangan baku).', '',
               '| Konfigurasi | α | Akurasi uji | F1-score makro |', '|---|---|---|---|']
        for lab, al in abl:
            m_, s_, f_ = at(al)
            md.append(f'| {lab} | {fmt_num(al)} | {fmt_pct(m_)} ± {fmt_num(s_ * 100)} | {fmt_num(f_)} |')
        md += ['', f'Pasangan uji: {len(y0):,} pasangan dari {n_au:,} sampel suara unik '.replace(',', '.') +
               f'(setiap sampel suara dipakai rata-rata {fmt_num(len(y0) / max(n_au, 1), 1)} kali).',
               f'Sebagai pembanding saja (jangan dilaporkan sebagai hasil): α terbaik bila dipilih langsung di data '
               f'uji = {fmt_num(float(alphas[i_tb]))} dengan akurasi {fmt_pct(acc_t.mean(0)[i_tb])}.', '',
               'Gambar: `sapuan_alpha.png`, `cm_fusi_test.png`. Tabel per kelas: `laporan_fusi_test.csv`.', '',
               'Per kelas pada α dipilih (pemasangan pertama, sehingga akurasinya bisa sedikit berbeda dari rata-rata):', '',
               md_report_table(rep_f), '']
        print(f'  fusi: α validasi = {a_star:.2f}; akurasi uji {at(a_star)[0]:.4f} ± {at(a_star)[1]:.4f}')
    else:
        print('  [info] sapuan α dilewati: butuh visual_val, visual_test, audio_val, audio_test')

    # ---------- 5.2.4: keputusan emosi majemuk ----------
    if have_fusion:
        def sets():
            return [fused(data['visual_test'], data['audio_test'], a_star, s) for s in seeds]
        src = f'penggabungan α = {fmt_num(a_star)}'
    elif 'visual_test' in data:
        def sets():
            return [(data['visual_test']['y'], data['visual_test']['P'])]
        src = 'model wajah saja (data fusi tidak lengkap)'
    else:
        sets = None
    if sets:
        S = sets()
        taus = [float(t) for t in a.taus.split(',')]
        rows_tau = [mean_stats([decision_stats(y, P, t, a.tau_conf, not a.no_neutral_rule) for y, P in S])
                    for t in taus]
        tcs = [float(t) for t in a.tau_confs.split(',')]
        rows_tc = [mean_stats([decision_stats(y, P, a.tau, tc, not a.no_neutral_rule) for y, P in S]) for tc in tcs]
        write_rows_csv(out / 'sapuan_tau.csv', rows_tau)
        write_rows_csv(out / 'sapuan_tau_conf.csv', rows_tc)
        plot_tau(rows_tau, out / 'sapuan_tau.png', a.tag)
        # pasangan majemuk yang paling sering muncul (pemasangan pertama)
        y, P = S[0]
        d = decide(P, a.tau, a.tau_conf, not a.no_neutral_rule)
        cp = np.flatnonzero(d['type'] == TYPE_COMPOUND)
        cnt = {}
        for i in cp:
            nm = pair_name(d['t1'][i], d['t2'][i])
            c = cnt.setdefault(nm, [0, 0, {}])
            c[0] += 1
            c[1] += int(y[i] in (d['t1'][i], d['t2'][i]))
            c[2][NAMES_ID[y[i]]] = c[2].get(NAMES_ID[y[i]], 0) + 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1][0])[:a.top_pairs]
        pair_rows = [dict(pasangan=k, jumlah=v[0], porsi_dari_majemuk=v[0] / max(len(cp), 1),
                          memuat_label_benar=v[1] / v[0],
                          label_sebenarnya=', '.join(f'{n} {c}' for n, c in sorted(v[2].items(), key=lambda x: -x[1])))
                     for k, v in top]
        write_rows_csv(out / 'pasangan_majemuk.csv', pair_rows)
        summary['keputusan'] = dict(sumber=src, tau_conf=a.tau_conf, aturan_netral=not a.no_neutral_rule,
                                    sapuan_tau=rows_tau, sapuan_tau_conf=rows_tc, pasangan_teratas=pair_rows)
        md += [f'## 5.2.4 Keputusan emosi majemuk — {src}', '',
               f'τ_conf = {fmt_num(a.tau_conf)}; kombinasi yang memuat Netral dijadikan tunggal'
               f'{" (aturan netral dimatikan)" if a.no_neutral_rule else ""}. '
               'Dataset tidak memiliki label majemuk, sehingga keputusan majemuk dinilai dari apakah dua emosi '
               'yang dilaporkan memuat label sebenarnya, bukan F1-score kombinasi emosi.', '',
               '| τ | Tunggal | Majemuk | Tidak yakin | Akurasi keputusan tunggal | Majemuk memuat label benar | '
               'Top-1 benar saat majemuk |', '|---|---|---|---|---|---|---|']
        for r in rows_tau:
            md.append(f"| {fmt_num(r['tau'])} | {fmt_pct(r['porsi_tunggal'], 1)} | {fmt_pct(r['porsi_majemuk'], 1)} | "
                      f"{fmt_pct(r['porsi_tidak_yakin'], 1)} | {fmt_pct(r['akurasi_tunggal'])} | "
                      f"{fmt_pct(r['majemuk_memuat_label_benar'])} | {fmt_pct(r['akurasi_top1_pada_majemuk'])} |")
        md += ['', f'Akurasi top-1 tanpa aturan keputusan: {fmt_pct(rows_tau[0]["akurasi_top1_semua"])}. '
               'Bila akurasi keputusan tunggal lebih tinggi dari angka ini dan top-1 saat majemuk lebih rendah, '
               'berarti keputusan majemuk memang muncul pada kasus yang ambigu bagi model.', '',
               f'Pengaruh τ_conf (τ = {fmt_num(a.tau)}):', '',
               '| τ_conf | Tunggal | Majemuk | Tidak yakin | Akurasi keputusan tunggal |', '|---|---|---|---|---|']
        for r in rows_tc:
            md.append(f"| {fmt_num(r['tau_conf'])} | {fmt_pct(r['porsi_tunggal'], 1)} | {fmt_pct(r['porsi_majemuk'], 1)} | "
                      f"{fmt_pct(r['porsi_tidak_yakin'], 1)} | {fmt_pct(r['akurasi_tunggal'])} |")
        md += ['', f'Pasangan majemuk terbanyak (τ = {fmt_num(a.tau)}):', '',
               '| Pasangan | Jumlah | Porsi dari keputusan majemuk | Memuat label benar | Label sebenarnya |',
               '|---|---|---|---|---|']
        for r in pair_rows:
            md.append(f"| {r['pasangan']} | {r['jumlah']} | {fmt_pct(r['porsi_dari_majemuk'], 1)} | "
                      f"{fmt_pct(r['memuat_label_benar'], 1)} | {r['label_sebenarnya']} |")
        md += ['', 'Gambar: `sapuan_tau.png`. Data lengkap: `sapuan_tau.csv`, `sapuan_tau_conf.csv`, '
               '`pasangan_majemuk.csv`.', '']

    # timing dari langkah prediksi, bila ada
    tm = {}
    for k, v in files.items():
        if v and Path(v).with_suffix('.timing.json').exists():
            tm[k] = json.loads(Path(v).with_suffix('.timing.json').read_text(encoding='utf-8'))
    if tm:
        summary['waktu_inferensi'] = tm
        md += ['## Waktu inferensi luring (pendukung 5.2.5)', '', '| Berkas | Keterangan | Rata-rata | p95 |',
               '|---|---|---|---|']
        for k, t in tm.items():
            md.append(f"| {k} | {t['keterangan']} | {fmt_num(t['rata2_ms'], 1)} ms | {fmt_num(t['p95_ms'], 1)} ms |")
        md.append('')

    (out / 'ringkasan.md').write_text('\n'.join(md), encoding='utf-8')
    (out / 'ringkasan.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Selesai. Lihat {out / "ringkasan.md"}')


# ======================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    v = sub.add_parser('predict-visual', help='prediksi model wajah pada folder per kelas')
    v.add_argument('--model', required=True, help='best.pt YOLOv8n-cls')
    v.add_argument('--data', required=True, help='folder dataset (berisi train/val/test atau langsung folder kelas)')
    v.add_argument('--split', default='test')
    v.add_argument('--out', required=True)
    v.add_argument('--imgsz', type=int, default=224)
    v.add_argument('--batch', type=int, default=64)
    v.add_argument('--device', default='cpu', help="'cpu' atau '0' untuk GPU")
    v.add_argument('--no-grayscale', action='store_true', help='jangan ubah citra ke grayscale')
    v.add_argument('--limit', type=int, default=0, help='ambil sebagian citra saja (uji cepat)')
    v.add_argument('--timing-samples', type=int, default=200, help='jumlah citra untuk ukur waktu (0 = lewati)')
    v.set_defaults(func=cmd_predict_visual)

    u = sub.add_parser('predict-audio', help='prediksi model suara')
    u.add_argument('--model', required=True, help='best_audio_cnn.pt')
    src = u.add_mutually_exclusive_group(required=True)
    src.add_argument('--manifest', help='CSV: path,label[,split][,speaker]')
    src.add_argument('--data', help='folder per kelas (boleh berisi train/val/test)')
    src.add_argument('--features', help='MFCC yang sudah diekstrak (.npy, bentuk N×40×94)')
    u.add_argument('--labels', help='label untuk --features (.npy)')
    u.add_argument('--audio-root', help='folder dasar untuk path relatif di manifest')
    u.add_argument('--split', default='test')
    u.add_argument('--out', required=True)
    u.add_argument('--audio-classes', default=','.join(EMOTIONS),
                   help='urutan kelas keluaran model audio saat dilatih (default: urutan alfabet Inggris)')
    u.add_argument('--mfcc-norm', action='store_true', help='normalisasi MFCC per koefisien (samakan dengan training)')
    u.add_argument('--batch', type=int, default=64)
    u.add_argument('--device', default='cpu')
    u.add_argument('--limit', type=int, default=0)
    u.add_argument('--timing-samples', type=int, default=100)
    u.set_defaults(func=cmd_predict_audio)

    z = sub.add_parser('analyze', help='hitung metrik, tabel, dan grafik dari berkas prediksi')
    z.add_argument('--pred', help='folder berisi visual_val.csv, visual_test.csv, audio_val.csv, audio_test.csv')
    for k in ('visual-val', 'visual-test', 'audio-val', 'audio-test'):
        z.add_argument(f'--{k}', help=f'berkas prediksi {k} (menimpa --pred)')
    z.add_argument('--out', default='hasil_offline')
    z.add_argument('--tag', default='audio per penutur', help='nama konfigurasi untuk judul tabel/grafik')
    z.add_argument('--seeds', type=int, default=5, help='jumlah pemasangan acak wajah–suara')
    z.add_argument('--alpha-step', type=float, default=0.05)
    z.add_argument('--alpha-proto', type=float, default=0.50, help='α yang dipakai purwarupa')
    z.add_argument('--tau', type=float, default=0.20)
    z.add_argument('--tau-conf', type=float, default=0.40)
    z.add_argument('--taus', default='0.10,0.15,0.20,0.25,0.30')
    z.add_argument('--tau-confs', default='0.30,0.40,0.50')
    z.add_argument('--no-neutral-rule', action='store_true', help='izinkan majemuk yang memuat Netral')
    z.add_argument('--top-pairs', type=int, default=10)
    z.set_defaults(func=cmd_analyze)

    a = ap.parse_args()
    if a.cmd == 'predict-audio' and a.features and not a.labels:
        ap.error('--features membutuhkan --labels')
    a.func(a)


if __name__ == '__main__':
    main()
