#!/usr/bin/env python3
"""
analyze_session.py — analisis log pengujian real-time dari session_logger.py
Tugas Akhir — Hasbi Huda Maulaya (140910220045)

Mengisi BAB V Subbab 5.2.4–5.2.8: Tabel 5.9 (emosi majemuk), Tabel 5.10 (waktu respons dan
FPS), Tabel 5.11–5.13 (jarak, pencahayaan, kebisingan, satu modalitas), dan baris 3–7 serta 9
Tabel 5.15.

    python analyze_session.py log_pengujian --out hasil_realtime
    python analyze_session.py log_pengujian/20261110_*_P01_*.csv --settle 1.5

--settle: detik pertama setelah label diganti tidak dihitung (peserta sedang berganti
ekspresi dan penyangga audio 3 detik masih berisi ucapan sebelumnya).
"""
import argparse
import csv
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EMOTIONS, NAMES_ID, plot_confusion, fmt_pct, fmt_num  # noqa: E402

ID = dict(zip(EMOTIONS, NAMES_ID))
LAT_TARGET_MS, FPS_TARGET, DUR_TARGET_MIN = 300.0, 20.0, 30.0


def ribuan(n):
    return format(int(n), ',').replace(',', '.')


def nama(t):
    return '+'.join(ID.get(x, x) for x in t.split('+')) if t else '-'


# ----------------------------------------------------------------------
def load_session(path):
    base = str(path)[:-4]
    meta = {}
    if Path(base + '_meta.json').exists():
        meta = json.loads(Path(base + '_meta.json').read_text(encoding='utf-8'))
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    col = {k: np.array([r[k] for r in rows]) for k in rows[0].keys()}
    num = lambda k: np.array([float(x) if x not in ('', None) else np.nan for x in col[k]])  # noqa: E731
    S = dict(t=num('t_rel_s'), truth=col['label_benar'], seg=num('segmen'), since=num('t_sejak_ganti_s'),
             face=num('wajah_terdeteksi').astype(int), vis_upd=num('visual_diperbarui').astype(int),
             top1v=col['top1_visual'], top1a=col['top1_audio'], top1f=col['top1_fusi'], top2f=col['top2_fusi'],
             jenis=col['jenis_keputusan'], tampil=col['label_tampil'], pasangan=col['pasangan_majemuk'],
             lat=num('latensi_ms'), fps=num('fps'), alpha=num('alpha'), conn=num('terhubung'),
             level=num('level_audio') if 'level_audio' in col else np.full(len(rows), np.nan))
    ev = []
    if Path(base + '_kejadian.csv').exists():
        with open(base + '_kejadian.csv', newline='', encoding='utf-8') as f:
            ev = list(csv.DictReader(f))
    meta.setdefault('peserta', '?')
    meta.setdefault('sesi', Path(path).stem)
    meta.setdefault('mode', 'fusi')
    return dict(path=str(path), meta=meta, S=S, events=ev)


def concat(sessions):
    """Gabungkan beberapa sesi; nomor segmen digeser agar tetap unik lintas sesi."""
    S = {k: np.concatenate([s['S'][k] for s in sessions]) for k in sessions[0]['S'] if k != 'seg'}
    segs, off = [], 0.0
    for s in sessions:
        v = s['S']['seg']
        segs.append(v + off)
        off += (np.nanmax(v) + 1) if np.isfinite(v).any() else 0
    S['seg'] = np.concatenate(segs)
    return S


def majority(vals):
    return Counter(vals).most_common(1)[0][0] if len(vals) else ''


def metrics(S, sessions, settle):
    n = len(S['t'])
    m = dict(frame=n)
    durs = [float(np.nanmax(s['S']['t']) - np.nanmin(s['S']['t'])) for s in sessions]
    m['durasi_s'] = float(sum(durs))
    m['durasi_terpanjang_menit'] = float(max(durs) / 60) if durs else 0.0
    m['fps_efektif'] = float(n / m['durasi_s']) if m['durasi_s'] > 0 else float('nan')
    m['fps_tercatat_rerata'] = float(np.nanmean(S['fps']))
    lat = S['lat'][np.isfinite(S['lat'])]
    m['latensi_rerata_ms'] = float(lat.mean()) if len(lat) else float('nan')
    m['latensi_median_ms'] = float(np.median(lat)) if len(lat) else float('nan')
    m['latensi_p95_ms'] = float(np.percentile(lat, 95)) if len(lat) else float('nan')
    m['latensi_maks_ms'] = float(lat.max()) if len(lat) else float('nan')
    m['porsi_latensi_maks_300ms'] = float((lat <= LAT_TARGET_MS).mean()) if len(lat) else float('nan')
    m['porsi_wajah_terdeteksi'] = float(S['face'].mean()) if n else float('nan')
    gaps = np.concatenate([np.diff(s['S']['t']) for s in sessions if len(s['S']['t']) > 1] or [np.array([])])
    m['jeda_maks_s'] = float(gaps.max()) if len(gaps) else 0.0
    m['jeda_lebih_1s'] = int((gaps > 1.0).sum())
    ev = [e for s in sessions for e in s['events']]
    m['kejadian_putus'] = sum(e['kejadian'] in ('putus', 'terputus', 'disconnect') for e in ev)
    m['kejadian_tanda'] = sum(e['kejadian'] == 'tanda' for e in ev)
    m['frame_tidak_terhubung'] = int((S['conn'] == 0).sum())

    lab = (S['truth'] != '') & (np.nan_to_num(S['since'], nan=-1) >= settle)
    single = lab & np.array(['+' not in t for t in S['truth']])
    comp = lab & ~single
    m['frame_berlabel'] = int(lab.sum())
    m['frame_tunggal_diperagakan'] = int(single.sum())

    def acc(mask, pred):
        return float((pred[mask] == S['truth'][mask]).mean()) if mask.any() else float('nan')
    m['akurasi_fusi_top1'] = acc(single, S['top1f'])
    m['akurasi_visual_top1'] = acc(single & (S['face'] == 1), S['top1v'])
    m['akurasi_audio_top1'] = acc(single, S['top1a'])
    m['akurasi_tampil'] = acc(single, S['tampil'])
    in2 = (S['top1f'] == S['truth']) | (S['top2f'] == S['truth'])
    longgar = np.where(S['jenis'] == 'majemuk', in2, S['tampil'] == S['truth'])
    m['akurasi_tampil_longgar'] = float(longgar[single].mean()) if single.any() else float('nan')
    for j in ('tunggal', 'majemuk', 'tidak yakin'):
        m[f'porsi_{j.replace(" ", "_")}'] = float((S['jenis'][single] == j).mean()) if single.any() else float('nan')
    sg = single & (S['jenis'] == 'tunggal')
    m['akurasi_keputusan_tunggal'] = acc(sg, S['top1f'])

    # tingkat percobaan (segmen): mayoritas keputusan dalam satu peragaan
    per_emo = defaultdict(lambda: dict(seg=0, ok_f=0, ok_t=0, ok_v=0, ok_a=0, fr=0, fr_f=0, fr_v=0, fr_vn=0, fr_a=0))
    for sid in np.unique(S['seg'][single]):
        mk = single & (S['seg'] == sid)
        t = S['truth'][mk][0]
        mf = majority(list(S['top1f'][mk]))
        mt = majority(list(S['tampil'][mk]))
        vmask = mk & (S['face'] == 1)
        mv = majority(list(S['top1v'][vmask])) if vmask.any() else ''
        ma = majority(list(S['top1a'][mk]))
        e = per_emo[t]
        e['seg'] += 1
        e['ok_f'] += int(mf == t)
        e['ok_t'] += int(mt == t)
        e['ok_v'] += int(mv == t)
        e['ok_a'] += int(ma == t)
        e['fr'] += int(mk.sum())
        e['fr_f'] += int((S['top1f'][mk] == t).sum())
        e['fr_v'] += int((S['top1v'][vmask] == t).sum())
        e['fr_vn'] += int(vmask.sum())
        e['fr_a'] += int((S['top1a'][mk] == t).sum())
    m['percobaan'] = int(sum(e['seg'] for e in per_emo.values()))
    m['percobaan_benar'] = int(sum(e['ok_f'] for e in per_emo.values()))
    m['percobaan_benar_tampil'] = int(sum(e['ok_t'] for e in per_emo.values()))
    m['per_emosi'] = {k: dict(v) for k, v in per_emo.items()}

    # emosi majemuk yang diperagakan (tombol h/j/k/l)
    m['frame_majemuk_diperagakan'] = int(comp.sum())
    if comp.any():
        # Keluaran sistem per frame: pasangan bila majemuk, label tampil bila tunggal / tidak yakin (netral).
        pred = np.where(S['jenis'] == 'majemuk', S['pasangan'], S['tampil'])
        exact = (S['jenis'] == 'majemuk') & (S['pasangan'] == S['truth'])
        # Minimal satu emosi benar: keluaran yang tampil memuat salah satu emosi yang diperagakan.
        anyhit = np.array([bool(set(p.split('+')) & set(t.split('+'))) for p, t in zip(pred, S['truth'])])
        from sklearn.metrics import f1_score
        labels = sorted(set(S['truth'][comp]))
        m['kelas_majemuk'] = labels
        f1_each = f1_score(S['truth'][lab], pred[lab], labels=labels, average=None, zero_division=0)
        m['per_majemuk'] = []
        for lb, f in zip(labels, f1_each):
            mk = comp & (S['truth'] == lb)
            m['per_majemuk'].append(dict(kelas=lb, percobaan=int(len(np.unique(S['seg'][mk]))), frame=int(mk.sum()),
                                         tepat=float(exact[mk].mean()), salah_satu_benar=float(anyhit[mk].mean()),
                                         f1=float(f)))
        # Baris "Rata-rata": rerata antarkelas (tiap emosi majemuk berbobot sama), sejalan dengan F1 makro.
        pm = m['per_majemuk']
        m['majemuk_tepat'] = float(np.mean([r['tepat'] for r in pm]))
        m['majemuk_salah_satu_benar'] = float(np.mean([r['salah_satu_benar'] for r in pm]))
        m['f1_makro_majemuk'] = float(np.mean([r['f1'] for r in pm]))
    return m


def cond_key(meta):
    return (meta.get('mode', 'fusi'), meta.get('jarak_m'), meta.get('cahaya') or '', meta.get('bising') or '')


def cond_text(meta):
    p = []
    if meta.get('jarak_m') is not None:
        p.append(f"{fmt_num(float(meta['jarak_m']), 1)} m")
    if meta.get('cahaya'):
        p.append(meta['cahaya'] + (f" ({meta['lux']:.0f} lux)" if meta.get('lux') else ''))
    if meta.get('bising'):
        p.append('bising ' + meta['bising'] + (f" (SNR {fmt_num(meta['snr_db'], 0)} dB)" if meta.get('snr_db') else ''))
    if meta.get('mode') and meta['mode'] != 'fusi':
        p.append(f"{meta['mode']} saja")
    return ', '.join(p) or '-'


def targets(meta):
    mode, jarak, cahaya, bising = cond_key(meta)
    out = []
    if mode == 'visual':
        out.append(('Gangguan satu modalitas: visual saja', 0.70))
    elif mode == 'audio':
        out.append(('Gangguan satu modalitas: audio saja', 0.65))
    else:
        ok_light = bising in ('', 'rendah')                 # bising sedang tidak dipakai untuk kriteria cahaya
        if not ok_light:
            pass
        elif cahaya == 'terang' and jarak is not None and float(jarak) in (0.5, 1.0):
            out.append((f'Jarak dan pencahayaan: terang, {fmt_num(float(jarak), 1)} m', 0.85))
        elif cahaya == 'sedang' and jarak is not None and float(jarak) == 1.5:
            out.append(('Jarak dan pencahayaan: sedang, 1,5 m', 0.80))
        elif cahaya == 'redup':
            out.append(('Jarak dan pencahayaan: redup', 0.70))
        if bising == 'rendah':
            out.append(('Kebisingan rendah (SNR > 20 dB)', 0.80))
        if bising == 'sedang':
            out.append(('Kebisingan sedang (SNR 10–20 dB)', 0.70))
    return out


def status(v, target, higher=True):
    if v is None or not np.isfinite(v):
        return 'belum ada data'
    return 'Tercapai' if (v >= target if higher else v <= target) else 'Belum tercapai'


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+', help='folder log atau berkas CSV')
    ap.add_argument('--out', default='hasil_realtime')
    ap.add_argument('--settle', type=float, default=1.0, help='detik diabaikan setelah label diganti')
    a = ap.parse_args()

    files = []
    for p in a.paths:
        pp = Path(p)
        if pp.is_dir():
            files += sorted(pp.glob('*.csv'))
        else:
            files += [Path(x) for x in sorted(glob.glob(p))]
    # _kejadian.csv: kejadian sesi; _kirim.csv: log pengiriman ke aplikasi HP
    # (fusion_webcam.py --web_url). Keduanya bukan log per frame.
    files = [f for f in files if not f.name.endswith(('_kejadian.csv', '_kirim.csv'))]
    sessions = [s for s in (load_session(f) for f in files) if s]
    if not sessions:
        raise SystemExit('Tidak ada log yang bisa dibaca.')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f'{len(sessions)} sesi dibaca')

    # ---- per sesi ----
    rows_s = []
    for s in sessions:
        m = metrics(s['S'], [s], a.settle)
        s['m'] = m
        rows_s.append(dict(berkas=Path(s['path']).name, peserta=s['meta']['peserta'], sesi=s['meta']['sesi'],
                           kondisi=cond_text(s['meta']), **{k: v for k, v in m.items()
                                                            if not isinstance(v, (dict, list))}))
    write_csv(out / 'ringkasan_sesi.csv', rows_s)

    # ---- per kondisi (gabungan peserta) ----
    groups = defaultdict(list)
    for s in sessions:
        groups[cond_key(s['meta'])].append(s)
    rows_k, crit_groups = [], defaultdict(list)
    mode_ord = {'fusi': 0, 'visual': 1, 'audio': 2}

    def sort_key(kv):
        mode, jarak, cahaya, bising = kv[0]
        return (mode_ord.get(mode, 9), {'': 0, 'rendah': 1, 'sedang': 2}.get(bising, 9),
                {'terang': 0, 'sedang': 1, 'redup': 2}.get(cahaya, 9), jarak if jarak is not None else 99)
    for key, ss in sorted(groups.items(), key=sort_key):
        m = metrics(concat(ss), ss, a.settle)
        meta = ss[0]['meta']
        rows_k.append(dict(kondisi=cond_text(meta), sesi=', '.join(sorted({x['meta']['sesi'] for x in ss})),
                           peserta=len({x['meta']['peserta'] for x in ss}),
                           **{k: v for k, v in m.items() if not isinstance(v, (dict, list))}))
        for name, tgt in targets(meta):
            crit_groups[(name, tgt)] += ss
    crit = []
    for (name, tgt), ss in crit_groups.items():
        m = metrics(concat(ss), ss, a.settle)
        crit.append(dict(aspek=name, target=tgt, hasil=m['akurasi_fusi_top1'], percobaan=m['percobaan'],
                         percobaan_benar=m['percobaan_benar'], sesi=', '.join(sorted({x['meta']['sesi'] for x in ss})),
                         status=status(m['akurasi_fusi_top1'], tgt)))
    write_csv(out / 'per_kondisi.csv', rows_k)

    # ---- keseluruhan ----
    allS = concat(sessions)
    M = metrics(allS, sessions, a.settle)
    fus = [s for s in sessions if s['meta'].get('mode', 'fusi') == 'fusi']
    F = metrics(concat(fus), fus, a.settle) if fus else None

    # per emosi (sesi mode fusi)
    rows_e = []
    if F:
        for e in EMOTIONS:
            d = F['per_emosi'].get(e)
            if not d:
                continue
            rows_e.append(dict(emosi=ID[e], percobaan=d['seg'], benar_fusi=d['ok_f'], benar_tampil=d['ok_t'],
                               benar_visual=d['ok_v'],
                               benar_audio=d['ok_a'], frame=d['fr'],
                               akurasi_frame_fusi=d['fr_f'] / max(d['fr'], 1),
                               akurasi_frame_visual=d['fr_v'] / max(d['fr_vn'], 1),
                               akurasi_frame_audio=d['fr_a'] / max(d['fr'], 1)))
        write_csv(out / 'per_emosi.csv', rows_e)
        lab = (allS['truth'] != '') & np.array(['+' not in t for t in allS['truth']]) & \
              (np.nan_to_num(allS['since'], nan=-1) >= a.settle) & \
              np.isin(np.arange(len(allS['t'])), np.flatnonzero(np.concatenate(
                  [np.full(len(s['S']['t']), s['meta'].get('mode', 'fusi') == 'fusi') for s in sessions])))
        if lab.any():
            from sklearn.metrics import confusion_matrix
            yt = [EMOTIONS.index(x) for x in allS['truth'][lab]]
            yp = [EMOTIONS.index(x) for x in allS['top1f'][lab]]
            plot_confusion(confusion_matrix(yt, yp, labels=range(7)), 'Confusion matrix pengujian real-time (fusi)',
                           out / 'cm_realtime.png')

    # ---- markdown ----
    md = ['# Ringkasan pengujian real-time', '',
          f'{len(sessions)} sesi, {len({s["meta"]["peserta"] for s in sessions})} peserta, '
          f'{ribuan(M["frame"])} frame. '
          f'{fmt_num(a.settle, 1)} detik pertama setelah label diganti tidak dihitung. '
          'Akurasi dihitung per frame terhadap label yang diperagakan; "percobaan" adalah satu kali peragaan '
          'emosi, dinilai benar bila hasil terbanyak selama peragaan sama dengan labelnya.', '',
          '## Per sesi', '',
          '| Sesi | Peserta | Kondisi | Durasi | FPS | Latensi rerata / p95 | Wajah terdeteksi | Akurasi fusi | '
          'Percobaan benar (top-1 / tampil) |', '|---|---|---|---|---|---|---|---|---|']
    for s in sessions:
        m = s['m']
        md.append(f"| {s['meta']['sesi']} | {s['meta']['peserta']} | {cond_text(s['meta'])} | "
                  f"{fmt_num(m['durasi_s'] / 60, 1)} menit | {fmt_num(m['fps_efektif'], 1)} | "
                  f"{fmt_num(m['latensi_rerata_ms'], 0)} / {fmt_num(m['latensi_p95_ms'], 0)} ms | "
                  f"{fmt_pct(m['porsi_wajah_terdeteksi'], 1)} | {fmt_pct(m['akurasi_fusi_top1'])} | "
                  f"{m['percobaan_benar']} / {m['percobaan_benar_tampil']} dari {m['percobaan']} |")
    md += ['', '## 5.2.5 Waktu respons dan laju pemrosesan (Tabel 5.10)', '',
           '| Ukuran | Hasil | Target | Status |', '|---|---|---|---|',
           f"| Latensi rata-rata (frame diterima → hasil tampil) | {fmt_num(M['latensi_rerata_ms'], 1)} ms | ≤ 300 ms | "
           f"{status(M['latensi_rerata_ms'], LAT_TARGET_MS, higher=False)} |",
           f"| Latensi persentil ke-95 | {fmt_num(M['latensi_p95_ms'], 1)} ms | ≤ 300 ms | "
           f"{status(M['latensi_p95_ms'], LAT_TARGET_MS, higher=False)} |",
           f"| Frame dengan latensi ≤ 300 ms | {fmt_pct(M['porsi_latensi_maks_300ms'], 1)} | | |",
           f"| Latensi maksimum | {fmt_num(M['latensi_maks_ms'], 1)} ms | | |",
           f"| Laju pemrosesan efektif | {fmt_num(M['fps_efektif'], 1)} FPS | ≥ 20 FPS | "
           f"{status(M['fps_efektif'], FPS_TARGET)} |",
           f"| Laju pemrosesan terendah antar sesi | {fmt_num(min(s['m']['fps_efektif'] for s in sessions), 1)} FPS | | |",
           '', 'Latensi diukur di server sejak frame diterima sampai hasil ditampilkan; waktu kirim jaringan dari '
           'robot belum termasuk.', '']
    md += ['## 5.2.6 dan 5.2.7 Kondisi pengujian (Tabel 5.11–5.13)', '',
           '| Kondisi | Sesi | Peserta | Frame | Wajah terdeteksi | Akurasi fusi | Akurasi visual | Akurasi audio | '
           'Akurasi tampil | Percobaan benar (top-1 / tampil) |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows_k:
        md.append(f"| {r['kondisi']} | {r['sesi']} | {r['peserta']} | {ribuan(r['frame'])} | " +
                  f"{fmt_pct(r['porsi_wajah_terdeteksi'], 1)} | {fmt_pct(r['akurasi_fusi_top1'])} | "
                  f"{fmt_pct(r['akurasi_visual_top1'])} | {fmt_pct(r['akurasi_audio_top1'])} | "
                  f"{fmt_pct(r['akurasi_tampil'])} | {r['percobaan_benar']} / {r['percobaan_benar_tampil']} dari "
                  f"{r['percobaan']} |")
    md += ['', 'Akurasi tampil menghitung apa yang benar-benar muncul di layar: keputusan majemuk dianggap salah '
           'dan "tidak yakin" dianggap Netral. Akurasi visual hanya dihitung pada frame yang wajahnya terdeteksi.', '',
           '### Perbandingan terhadap kriteria (Tabel 5.15)', '',
           '| Aspek | Sesi | Target | Hasil (akurasi fusi top-1) | Percobaan benar (top-1) | Status |',
           '|---|---|---|---|---|---|']
    for c in crit:
        md.append(f"| {c['aspek']} | {c['sesi']} | ≥ {fmt_pct(c['target'], 0)} | {fmt_pct(c['hasil'])} | "
                  f"{c['percobaan_benar']}/{c['percobaan']} | {c['status']} |")
    if not crit:
        md.append('| (tidak ada sesi dengan kondisi yang cocok dengan Tabel 2.2) | | | | | |')
    md += ['', 'Sesi dengan kebisingan sedang tidak dipakai untuk kriteria jarak dan pencahayaan.']
    md += ['', '## Keandalan operasi', '',
           f"Sesi terpanjang {fmt_num(M['durasi_terpanjang_menit'], 1)} menit (target ≥ 30 menit: "
           f"{status(M['durasi_terpanjang_menit'], DUR_TARGET_MIN)}). Jeda antar frame terlama "
           f"{fmt_num(M['jeda_maks_s'], 2)} s; {M['jeda_lebih_1s']} jeda lebih dari 1 detik; "
           f"{M['kejadian_putus']} kejadian koneksi terputus tercatat; "
           f"{M['frame_tidak_terhubung']} frame saat robot tidak terhubung.", '']
    if F and F.get('frame_majemuk_diperagakan'):
        md += ['## Emosi majemuk yang diperagakan (Tabel 5.9)', '',
               f"Kelas: {', '.join(nama(x) for x in F['kelas_majemuk'])}. "
               f"Keputusan majemuk tepat pasangannya: {fmt_pct(F['majemuk_tepat'])}; minimal salah satu emosi benar: "
               f"{fmt_pct(F['majemuk_salah_satu_benar'])}; F1-score makro kombinasi emosi: "
               f"{fmt_pct(F['f1_makro_majemuk'])} (target ≥ 60%: {status(F['f1_makro_majemuk'], 0.60)}).", '',
               '| Emosi majemuk diperagakan | Jumlah percobaan | Keputusan majemuk tepat | Minimal satu emosi benar | '
               'F1-score |', '|---|---|---|---|---|']
        for r in F['per_majemuk']:
            md.append(f"| {nama(r['kelas'])} | {r['percobaan']} | {fmt_pct(r['tepat'], 1)} | "
                      f"{fmt_pct(r['salah_satu_benar'], 1)} | {fmt_num(r['f1'])} |")
        md += [f"| Rata-rata | {sum(r['percobaan'] for r in F['per_majemuk'])} | {fmt_pct(F['majemuk_tepat'], 1)} | "
               f"{fmt_pct(F['majemuk_salah_satu_benar'], 1)} | {fmt_num(F['f1_makro_majemuk'])} |", '',
               'Label kebenaran di sini adalah emosi yang diminta untuk diperagakan, bukan hasil anotasi. '
               'F1 = 2·TP / (2·TP + FP + FN) per frame; FP dihitung dari frame peragaan emosi lain '
               '(tunggal maupun majemuk) yang diputuskan sebagai pasangan tersebut. Baris rata-rata '
               'adalah rerata antarkelas.', '']
    if rows_e:
        md += ['## Per emosi (untuk kolom hasil PW-03..09 dan PS-03..09)', '',
               '| Emosi | Percobaan | Benar (fusi top-1) | Benar (tampil) | Benar (visual) | Benar (audio) | '
               'Akurasi frame fusi | Akurasi frame visual | Akurasi frame audio |', '|---|---|---|---|---|---|---|---|---|']
        for r in rows_e:
            md.append(f"| {r['emosi']} | {r['percobaan']} | {r['benar_fusi']} | {r['benar_tampil']} | {r['benar_visual']} | "
                      f"{r['benar_audio']} | {fmt_pct(r['akurasi_frame_fusi'], 1)} | "
                      f"{fmt_pct(r['akurasi_frame_visual'], 1)} | {fmt_pct(r['akurasi_frame_audio'], 1)} |")
        md += ['', 'Gambar: `cm_realtime.png`. Data: `ringkasan_sesi.csv`, `per_kondisi.csv`, `per_emosi.csv`.', '']
    (out / 'ringkasan_realtime.md').write_text('\n'.join(md), encoding='utf-8')
    (out / 'ringkasan_realtime.json').write_text(json.dumps(dict(keseluruhan={k: v for k, v in M.items()
                                                                              if k != 'per_emosi'},
                                                                 kriteria=crit), indent=2, ensure_ascii=False,
                                                            default=str), encoding='utf-8')
    print(f'Selesai. Lihat {out / "ringkasan_realtime.md"}')


if __name__ == '__main__':
    main()
