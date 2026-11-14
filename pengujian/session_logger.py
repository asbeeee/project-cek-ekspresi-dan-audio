"""
session_logger.py — pencatat per frame untuk pengujian real-time
Tugas Akhir — Hasbi Huda Maulaya (140910220045)

Mencatat setiap frame yang diproses server ke CSV: label kebenaran yang sedang
diperagakan peserta (diisi operator lewat tombol), hasil model wajah, suara, dan
fusi, jenis keputusan, waktu respons, FPS, serta status koneksi. Tidak menyimpan
citra maupun suara, hanya angka.

Tombol (di jendela OpenCV server):
  1 Marah  2 Jijik  3 Takut  4 Senang  5 Netral  6 Sedih  7 Terkejut
  h Senang+Terkejut   j Marah+Jijik   k Takut+Terkejut   l Marah+Sedih   (emosi majemuk diperagakan)
  0 kosongkan label (jeda / pergantian ekspresi)
  m tandai kejadian (mis. "kabel dilepas"), dicatat ke berkas _kejadian.csv

Cara pasang singkat (lihat PANDUAN_PENGUJIAN.md untuk lengkapnya):
    from session_logger import SessionLogger, add_logger_args
    add_logger_args(parser)                       # menambah --peserta, --sesi, --jarak, ...
    log = SessionLogger.from_args(args, alpha=ALPHA, tau=TAU, tau_conf=TAU_CONF)
    t_recv = log.now()                            # saat frame diterima dari robot
    ... deteksi wajah, inferensi, fusi, keputusan, tampilkan ...
    log.log(t_recv, face_box, p_visual, p_audio, p_final, result, fps, alpha=ALPHA, tau=TAU)
    frame = log.draw_hud(frame)                   # sebelum cv2.imshow
    log.handle_key(key)                           # setelah cv2.waitKey
    log.close()                                   # di blok finally
"""
import atexit
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    from common import EMOTIONS, NAMES_ID, decide, TYPE_NAMES
except ImportError:                                    # bila common.py tidak ikut disalin
    EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    NAMES_ID = ['Marah', 'Jijik', 'Takut', 'Senang', 'Netral', 'Sedih', 'Terkejut']
    decide, TYPE_NAMES = None, {0: 'tunggal', 1: 'majemuk', 2: 'tidak yakin'}

TRUTH_KEYS = {
    '1': 'angry', '2': 'disgust', '3': 'fear', '4': 'happy', '5': 'neutral', '6': 'sad', '7': 'surprise',
    'h': 'happy+surprise', 'j': 'angry+disgust', 'k': 'fear+surprise', 'l': 'angry+sad',
    '0': '',
}
_ID = dict(zip(EMOTIONS, NAMES_ID))


def truth_text(t):
    if not t:
        return '-'
    return '+'.join(_ID[x] for x in t.split('+'))


def canon_pair(a, b):
    return '+'.join(sorted((EMOTIONS[int(a)], EMOTIONS[int(b)])))


def add_logger_args(parser):
    g = parser.add_argument_group('pencatatan pengujian')
    g.add_argument('--log-dir', default='log_pengujian', help='folder keluaran log')
    g.add_argument('--no-log', action='store_true', help='matikan pencatatan')
    g.add_argument('--peserta', default='P00', help='kode peserta, mis. P01 (jangan nama asli)')
    g.add_argument('--sesi', default='S0', help='kode sesi pada lembar pencatatan, mis. S1')
    g.add_argument('--jarak', type=float, default=None, help='jarak wajah ke kamera (m): 0.5 / 1.0 / 1.5')
    g.add_argument('--cahaya', default='', choices=['', 'terang', 'sedang', 'redup'])
    g.add_argument('--lux', type=float, default=None, help='hasil ukur lux meter')
    g.add_argument('--bising', default='', choices=['', 'rendah', 'sedang'], help='kategori kebisingan')
    g.add_argument('--snr', type=float, default=None, help='SNR terukur (dB) bila ada')
    g.add_argument('--mode', default='fusi', choices=['fusi', 'visual', 'audio'],
                   help='fusi, visual saja (α=1), atau audio saja (α=0)')
    g.add_argument('--catatan', default='')
    return parser


class SessionLogger:
    COLS = ['frame', 'waktu', 't_rel_s', 'label_benar', 'segmen', 't_sejak_ganti_s',
            'wajah_terdeteksi', 'visual_diperbarui', 'top1_visual', 'conf_visual', 'top1_audio', 'conf_audio',
            'top1_fusi', 'p1', 'top2_fusi', 'p2', 'selisih', 'jenis_keputusan', 'label_tampil', 'pasangan_majemuk',
            'latensi_ms', 'fps', 'alpha', 'tau', 'tau_conf', 'terhubung', 'sumber_audio', 'level_audio'] + \
           [f'pv_{e}' for e in EMOTIONS] + [f'pa_{e}' for e in EMOTIONS] + [f'pf_{e}' for e in EMOTIONS]

    def __init__(self, log_dir='log_pengujian', peserta='P00', sesi='S0', jarak=None, cahaya='', lux=None,
                 bising='', snr=None, mode='fusi', catatan='', alpha=0.5, tau=0.20, tau_conf=0.40,
                 enabled=True, flush_every=30, extra_meta=None):
        self.enabled = enabled
        self.alpha, self.tau, self.tau_conf = alpha, tau, tau_conf
        self.truth, self.segment, self.t_change = '', 0, time.perf_counter()
        self.n, self.t0 = 0, time.perf_counter()
        self.flush_every = flush_every
        self.last_key_msg, self.last_key_t = '', 0.0
        if not enabled:
            return
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base = Path(log_dir) / f'{stamp}_{peserta}_{sesi}'
        self.path = str(base) + '.csv'
        self.meta = dict(peserta=peserta, sesi=sesi, jarak_m=jarak, cahaya=cahaya, lux=lux, bising=bising,
                         snr_db=snr, mode=mode, catatan=catatan, alpha=alpha, tau=tau, tau_conf=tau_conf,
                         mulai=datetime.now().isoformat(timespec='seconds'), berkas=os.path.basename(self.path))
        # Info tambahan dari program pemanggil (model, sumber kamera, dsb.) supaya
        # tiap sesi bisa dilacak konfigurasinya saat menulis laporan.
        if extra_meta:
            self.meta.update(extra_meta)
        Path(str(base) + '_meta.json').write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding='utf-8')
        self.f = open(self.path, 'w', newline='', encoding='utf-8')
        self.w = csv.writer(self.f)
        self.w.writerow(self.COLS)
        self.fe = open(str(base) + '_kejadian.csv', 'w', newline='', encoding='utf-8')
        self.we = csv.writer(self.fe)
        self.we.writerow(['waktu', 't_rel_s', 'kejadian', 'keterangan'])
        self.event('mulai', f'{peserta} {sesi} mode={mode}')
        atexit.register(self.close)
        print(f'[log] mencatat ke {self.path}')

    @classmethod
    def from_args(cls, args, alpha, tau, tau_conf, extra_meta=None):
        return cls(log_dir=args.log_dir, peserta=args.peserta, sesi=args.sesi, jarak=args.jarak, cahaya=args.cahaya,
                   lux=args.lux, bising=args.bising, snr=args.snr, mode=args.mode, catatan=args.catatan,
                   alpha=alpha, tau=tau, tau_conf=tau_conf, enabled=not args.no_log, extra_meta=extra_meta)

    @staticmethod
    def mode_alpha(mode, default):
        """α yang sesuai mode pengujian: visual saja = 1, audio saja = 0."""
        return {'visual': 1.0, 'audio': 0.0}.get(mode, default)

    @staticmethod
    def now():
        return time.perf_counter()

    # ------------------------------------------------------------------
    def set_truth(self, t):
        if t != self.truth:
            self.truth = t
            self.segment += 1
            self.t_change = time.perf_counter()

    def handle_key(self, key):
        """Panggil dengan hasil cv2.waitKey(1) & 0xFF. Mengembalikan True bila tombol dipakai pencatat."""
        if key is None or key < 0 or key == 255:
            return False
        ch = chr(key).lower() if key < 128 else ''
        if ch in TRUTH_KEYS:
            self.set_truth(TRUTH_KEYS[ch])
            self.last_key_msg, self.last_key_t = f'Label: {truth_text(self.truth)}', time.perf_counter()
            return True
        if ch == 'm':
            self.event('tanda', 'ditandai operator')
            self.last_key_msg, self.last_key_t = 'Kejadian ditandai', time.perf_counter()
            return True
        return False

    def event(self, name, detail=''):
        """Catat kejadian, mis. log.event('putus', 'koneksi robot terputus') / log.event('tersambung')."""
        if not self.enabled:
            return
        self.we.writerow([datetime.now().isoformat(timespec='milliseconds'),
                          f'{time.perf_counter() - self.t0:.3f}', name, detail])
        self.fe.flush()

    # ------------------------------------------------------------------
    def log(self, t_recv, face_box, p_visual, p_audio, p_final, result=None, fps=0.0, alpha=None, tau=None,
            tau_conf=None, connected=True, audio_source='', audio_level=None, visual_updated=None):
        """
        t_recv     : log.now() saat frame diterima (sebelum deteksi wajah)
        result     : dict hasil compound_emotion_decision (boleh None; akan dihitung ulang)
        Panggil SETELAH hasil ditampilkan (setelah cv2.imshow) agar latensi mencakup penampilan.
        """
        if not self.enabled:
            return
        t_done = time.perf_counter()
        pv, pa, pf = (np.asarray(x, dtype=float).ravel() for x in (p_visual, p_audio, p_final))
        alpha = self.alpha if alpha is None else alpha
        tau = self.tau if tau is None else tau
        tau_conf = self.tau_conf if tau_conf is None else tau_conf
        order = np.argsort(-pf, kind='stable')
        t1, t2 = int(order[0]), int(order[1])
        jenis, tampil, pasangan = self._decision(pf, result, tau, tau_conf, t1, t2)
        face = face_box is not None
        row = [self.n, datetime.now().isoformat(timespec='milliseconds'), f'{t_done - self.t0:.3f}', self.truth,
               self.segment if self.truth else '', f'{t_done - self.t_change:.3f}' if self.truth else '',
               int(face), int(face if visual_updated is None else bool(visual_updated)),
               EMOTIONS[int(pv.argmax())], f'{pv.max():.4f}', EMOTIONS[int(pa.argmax())], f'{pa.max():.4f}',
               EMOTIONS[t1], f'{pf[t1]:.4f}', EMOTIONS[t2], f'{pf[t2]:.4f}', f'{pf[t1] - pf[t2]:.4f}',
               jenis, tampil, pasangan, f'{(t_done - t_recv) * 1000:.2f}', f'{fps:.2f}',
               f'{alpha:.2f}', f'{tau:.2f}', f'{tau_conf:.2f}', int(bool(connected)), audio_source,
               '' if audio_level is None else f'{audio_level:.5f}'] + \
              [f'{v:.4f}' for v in pv] + [f'{v:.4f}' for v in pa] + [f'{v:.4f}' for v in pf]
        self.w.writerow(row)
        self.n += 1
        if self.n % self.flush_every == 0:
            self.f.flush()

    def _decision(self, pf, result, tau, tau_conf, t1, t2):
        typ = None
        if isinstance(result, dict) and 'type' in result:
            typ = str(result['type']).strip().lower().replace('_', ' ')
            typ = {'single': 'tunggal', 'compound': 'majemuk', 'uncertain': 'tidak yakin',
                   'unsure': 'tidak yakin'}.get(typ, typ)
        if typ not in ('tunggal', 'majemuk', 'tidak yakin'):
            if decide is not None:
                d = decide(pf[None], tau, tau_conf)
                typ = TYPE_NAMES[int(d['type'][0])]
            else:
                typ = 'tidak yakin' if pf[t1] < tau_conf else ('tunggal' if pf[t1] - pf[t2] >= tau else 'majemuk')
        if isinstance(result, dict) and typ == 'majemuk' and 'c1' in result and 'c2' in result:
            t1, t2 = int(result['c1']), int(result['c2'])
        if typ == 'tidak yakin':
            return typ, 'neutral', ''
        if typ == 'majemuk':
            return typ, canon_pair(t1, t2), canon_pair(t1, t2)
        return typ, EMOTIONS[t1], ''

    # ------------------------------------------------------------------
    def draw_hud(self, frame):
        """Tulis status pencatatan di pojok kanan bawah frame (tidak ikut tersimpan)."""
        if not self.enabled:
            return frame
        import cv2
        h, w = frame.shape[:2]
        txt = f'REC {self.meta["peserta"]} {self.meta["sesi"]} | benar: {truth_text(self.truth)}'
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x0, y0 = w - tw - 16, h - 14
        cv2.rectangle(frame, (x0 - 6, y0 - th - 8), (w - 6, y0 + 6), (25, 25, 25), -1)
        cv2.circle(frame, (x0 + 4, y0 - th // 2), 4, (0, 0, 230), -1)
        cv2.putText(frame, txt[3:], (x0 + 12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)
        if self.last_key_msg and time.perf_counter() - self.last_key_t < 1.5:
            cv2.putText(frame, self.last_key_msg, (x0 + 12, y0 - th - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (120, 230, 255), 1)
        return frame

    def close(self):
        if not self.enabled or self.f.closed:
            return
        self.event('selesai', f'{self.n} frame')
        self.f.close()
        self.fe.close()
        print(f'[log] {self.n} frame tersimpan di {self.path}')
