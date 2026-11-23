#!/usr/bin/env python3
"""
cek_arah.py - cek arah tiap sendi lengan, satu per satu (ROBOT BERGERAK)
Tugas Akhir - Hasbi Huda Maulaya (140910220045)

Hentikan emotion_gesture_node.py dulu, robot berdiri dan dipegangi.
Skrip menggerakkan SATU sendi sedikit, menahannya sampai dijawab, lalu bertanya
ke mana tangan bergerak. Setelah dijawab, sendi kembali ke awal. Setiap gerakan
juga membaca posisi servo sebelum dan sesudah, untuk melihat apakah servonya
benar-benar bergerak walaupun tidak terlihat.

    python3 /home/ubuntu/ainex_emotion_gesture/scripts/cek_arah.py            lengan kanan, 4 sendi
    python3 /home/ubuntu/ainex_emotion_gesture/scripts/cek_arah.py --siku     lengan kanan, putaran lengan atas
    python3 /home/ubuntu/ainex_emotion_gesture/scripts/cek_arah.py --kiri     lengan kiri, keenam tes

--siku: siku ditekuk dulu, lalu lengan atas (el_pitch) diputar ke dua arah.
--kiri: nilai dicerminkan (kiri = 1000 - kanan), jadi jawaban yang benar seharusnya
sama dengan lengan kanan.
"""
from pathlib import Path
import sys
import time

import yaml

CONFIG = Path(__file__).resolve().parent.parent / 'config/gestures.yaml'
UJI = [('r_sho_pitch', +100), ('r_sho_roll', +100), ('r_el_pitch', +100), ('r_el_yaw', -150)]
DASAR_SIKU = {'r_el_yaw': 700}
UJI_SIKU = [('r_el_pitch', +150), ('r_el_pitch', -150)]
JAWAB = {'d': 'depan', 'b': 'belakang', 'l': 'keluar ke samping', 'k': 'ke arah badan/dada',
         'a': 'naik', 'p': 'memutar', 't': 'tidak terlihat'}


def ke_kiri(n):
    return 'l_' + n[2:]


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    s = cfg['servo']
    ids, awal = s['id'], dict(s['posisi_awal'])
    kiri = '--kiri' in sys.argv
    siku = '--siku' in sys.argv
    if kiri:
        uji = [(ke_kiri(n), -d, False) for n, d in UJI] + [(ke_kiri(n), -d, True) for n, d in UJI_SIKU]
    else:
        uji = [(n, d, siku) for n, d in (UJI_SIKU if siku else UJI)]
    uji = [u for u in uji if u[0] in ids]          # sendi yang tidak dipakai (mis. el_pitch) dilewati
    sisi = 'kiri' if kiri else 'kanan'
    if input('Robot akan bergerak. Node gerakan sudah dihentikan dan robot dipegangi? Ketik YA: ').strip() != 'YA':
        print('Batal.')
        return
    from ainex_kinematics.motion_manager import MotionManager
    mm = MotionManager(cfg.get('folder_aksi', '/home/ubuntu/software/ainex_controller/ActionGroups'))

    def kirim(pos, durasi):
        mm.set_servos_position(int(durasi * 1000), [[ids[n], int(pos[n])] for n in ids])
        time.sleep(durasi + 0.1)

    def baca(n):
        try:
            return mm.get_servos_position(ids[n])
        except Exception as e:                     # fungsi/format berbeda: tampilkan saja errornya
            return 'gagal dibaca (%s)' % e

    print('Ke posisi awal...')
    kirim(awal, 1.5)
    hasil = []
    pilihan = '  '.join('%s=%s' % kv for kv in JAWAB.items())
    try:
        for i, (n, d, tekuk) in enumerate(uji, 1):
            dasar = dict(awal)
            if tekuk:
                for k, v in DASAR_SIKU.items():
                    if kiri:
                        dasar[ke_kiri(k)] = 1000 - v
                    else:
                        dasar[k] = v
                print('\nSiku %s ditekuk dulu. Ingat posisi lengan bawah sekarang.' % sisi)
                kirim(dasar, 1.0)
            input('\n[%d/%d] Perhatikan TANGAN %s. Tekan Enter untuk menggerakkan %s %+d...'
                  % (i, len(uji), sisi.upper(), n, d))
            sebelum = baca(n)
            pos = dict(dasar)
            pos[n] = dasar[n] + d
            kirim(pos, 1.0)
            sesudah = baca(n)
            print('  posisi servo %s: sebelum %s, sesudah %s (perintah %d)' % (n, sebelum, sesudah, pos[n]))
            jawab = ''
            while jawab not in JAWAB:
                jawab = input('  Tangan %s bergerak ke mana? (%s): ' % (sisi, pilihan)).strip().lower()[:1]
            hasil.append('%s%s %+d: %s | servo %s -> %s'
                         % ('(siku ditekuk) ' if tekuk else '', n, d, JAWAB[jawab], sebelum, sesudah))
            kirim(dasar, 1.0)
            if tekuk:
                kirim(awal, 1.0)
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        kirim(awal, 1.5)
    print('\n=== Salin baris di bawah ini ke Claude ===')
    for h in hasil:
        print(h)


if __name__ == '__main__':
    main()
