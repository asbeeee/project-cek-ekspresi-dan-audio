#!/usr/bin/env python3
"""
atur_pose.py - setel pose lengan satu sendi demi satu sendi (ROBOT BERGERAK)
Tugas Akhir - Hasbi Huda Maulaya (140910220045)

Untuk merapikan gerakan tangan di gestures.yaml (misalnya tangan kurang sampai ke dada).
Hentikan emotion_gesture_node.py dulu, robot berdiri dan dipegangi.

    python3 /home/ubuntu/ainex_emotion_gesture/scripts/atur_pose.py

Perintah:
    lihat              posisi semua sendi sekarang
    r_el_yaw 480       pindah ke nilai mutlak
    r_el_yaw -40       geser relatif (+ atau -), paling jauh 150 per perintah
    20 -40             boleh memakai nomor ID servo
    cermin             salin lengan kanan ke lengan kiri (kiri = 1000 - kanan)
    simpan sedih       cetak baris 'sendi:' siap tempel ke gestures.yaml, juga disimpan
                       ke config/pose_rekaman.yaml
    awal               kembali ke posisi awal
    keluar             kembali ke posisi awal lalu berhenti

Nilai selalu dijaga di dalam servo.batas pada gestures.yaml.
"""
from pathlib import Path
import time

import yaml

CONFIG = Path(__file__).resolve().parent.parent / 'config/gestures.yaml'
REKAMAN = CONFIG.parent / 'pose_rekaman.yaml'
LANGKAH_MAKS = 150


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    s = cfg['servo']
    ids, awal, batas = s['id'], dict(s['posisi_awal']), s['batas']
    nama_dari_id = {v: k for k, v in ids.items()}
    print(__doc__.split('Perintah:')[1].split('Nilai selalu')[0])
    if input('Robot akan bergerak. Node gerakan sudah dihentikan dan robot dipegangi? Ketik YA: ').strip() != 'YA':
        print('Batal.')
        return
    from ainex_kinematics.motion_manager import MotionManager
    mm = MotionManager(cfg.get('folder_aksi', '/home/ubuntu/software/ainex_controller/ActionGroups'))
    kini = dict(awal)

    def kirim(durasi):
        mm.set_servos_position(int(durasi * 1000), [[ids[n], int(kini[n])] for n in ids])
        time.sleep(durasi + 0.05)

    def lihat():
        for n in sorted(ids, key=ids.get):
            beda = kini[n] - awal[n]
            print('  %-12s id %-2d  %4d   (awal %d%s, batas %d-%d)'
                  % (n, ids[n], kini[n], awal[n], '' if not beda else ', %+d' % beda, batas[n][0], batas[n][1]))

    print('Ke posisi awal...')
    kirim(1.5)
    lihat()
    try:
        while True:
            bagian = input('pose> ').strip().split()
            if not bagian:
                continue
            p = bagian[0].lower()
            if p in ('keluar', 'q', 'exit'):
                break
            if p == 'lihat':
                lihat()
            elif p == 'awal':
                kini = dict(awal)
                kirim(1.2)
            elif p == 'cermin':
                baru = dict(kini)
                for n in ids:
                    if n.startswith('r_') and 'l_' + n[2:] in ids:
                        baru['l_' + n[2:]] = 1000 - kini[n]
                luar = [n for n in baru if not batas[n][0] <= baru[n] <= batas[n][1]]
                if luar:
                    print('  Tidak jadi: di luar batas untuk %s' % ', '.join(luar))
                    continue
                gerak = max(abs(baru[n] - kini[n]) for n in ids)
                kini = baru
                kirim(max(0.4, gerak / 300.0))
                lihat()
            elif p == 'simpan':
                label = bagian[1] if len(bagian) > 1 else 'pose'
                beda = {n: kini[n] for n in sorted(ids, key=ids.get) if kini[n] != awal[n]}
                baris = 'sendi: {%s}' % ', '.join('%s: %d' % kv for kv in beda.items())
                print('  ' + baris)
                lama = {}
                if REKAMAN.exists():
                    lama = yaml.safe_load(REKAMAN.read_text(encoding='utf-8')) or {}
                lama[label] = beda
                REKAMAN.write_text(yaml.safe_dump(lama, sort_keys=False, allow_unicode=True), encoding='utf-8')
                print('  Tersimpan di %s sebagai "%s".' % (REKAMAN, label))
            elif len(bagian) == 2:
                n = p
                if n.isdigit():
                    n = nama_dari_id.get(int(n), n)
                if n not in ids:
                    print('  Sendi tidak dikenal. Pilihan: %s' % ', '.join(sorted(ids, key=ids.get)))
                    continue
                try:
                    v = bagian[1]
                    target = kini[n] + int(v) if v[0] in '+-' else int(v)
                except ValueError:
                    print('  Nilai harus angka, mis. 480 atau -40')
                    continue
                if not batas[n][0] <= target <= batas[n][1]:
                    print('  Di luar batas %s: %d-%d' % (n, batas[n][0], batas[n][1]))
                    continue
                if abs(target - kini[n]) > LANGKAH_MAKS:
                    print('  Terlalu jauh sekali gerak (maks %d). Pecah jadi beberapa perintah.' % LANGKAH_MAKS)
                    continue
                gerak = abs(target - kini[n])
                kini[n] = target
                kirim(max(0.3, gerak / 300.0))
                print('  %s = %d' % (n, target))
            else:
                print('  Perintah tidak dikenal. Contoh: r_el_yaw -40 | lihat | cermin | simpan sedih | keluar')
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        print('Kembali ke posisi awal...')
        kini = dict(awal)
        kirim(1.5)


if __name__ == '__main__':
    main()
