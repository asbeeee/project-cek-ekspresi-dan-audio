#!/usr/bin/env python3
"""
coba_7_emosi.py - kirim 7 emosi ke node gerakan robot satu per satu
Tugas Akhir - Hasbi Huda Maulaya (140910220045)

Untuk mencoba gerakan robot tanpa kamera dan tanpa model. Jalankan di laptop
setelah emotion_gesture_node.py jalan di robot (robot/README_GERAK.md).

    $env:AINEX_RESPONSE_TOKEN='token-yang-sama-dengan-di-robot'
    python robot\\coba_7_emosi.py
    python robot\\coba_7_emosi.py --emosi sad,happy        hanya sebagian
    python robot\\coba_7_emosi.py --jeda 3                 jeda lebih lama antar emosi

Urutan: Senang, Sedih, Terkejut, Takut, Marah, Jijik, lalu Netral.
Netral seharusnya ditolak node (robot diam).
"""
import argparse
import getpass
import json
import os
import sys
import time
import uuid
from urllib.error import HTTPError
from urllib.request import Request, urlopen

EMOSI = [('happy', 'Senang'), ('sad', 'Sedih'), ('surprise', 'Terkejut'), ('fear', 'Takut'),
         ('angry', 'Marah'), ('disgust', 'Jijik'), ('neutral', 'Netral')]


def kirim(url, token, method, path, body=None, timeout=15):
    data = None if body is None else json.dumps(body).encode('utf-8')
    req = Request(url + path, data=data, method=method,
                  headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
    try:
        with urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b'{}')
    except HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b'{}')
        except ValueError:
            return e.code, {}


def main():
    ap = argparse.ArgumentParser(description='Kirim 7 emosi ke node gerakan robot satu per satu.')
    ap.add_argument('--url', default='http://192.168.50.10:8093', help='alamat node gerakan di robot')
    ap.add_argument('--emosi', default=','.join(e for e, _ in EMOSI),
                    help='daftar emosi dipisah koma (bawaan: ketujuhnya)')
    ap.add_argument('--jeda', type=float, default=2.0, help='detik jeda setelah tiap gerakan (bawaan 2)')
    a = ap.parse_args()
    url = a.url.rstrip('/')
    nama = dict(EMOSI)
    daftar = [e.strip() for e in a.emosi.split(',') if e.strip()]
    salah = [e for e in daftar if e not in nama]
    if salah:
        print('Emosi tidak dikenal: %s. Pilihan: %s' % (', '.join(salah), ', '.join(nama)))
        return 1

    token = os.environ.get('AINEX_RESPONSE_TOKEN', '')
    if len(token) < 16:
        token = getpass.getpass('Token robot (sama dengan AINEX_RESPONSE_TOKEN di robot): ')

    try:
        code, st = kirim(url, token, 'GET', '/status', timeout=4)
    except Exception as e:
        print('Tidak bisa menghubungi %s (%s).' % (url, e))
        print('Cek: kabel LAN, robot menyala, dan emotion_gesture_node.py sudah jalan di robot.')
        return 1
    if code == 401:
        print('Ditolak 401: token di laptop tidak sama dengan AINEX_RESPONSE_TOKEN di robot.')
        return 1
    if code != 200:
        print('Node menjawab HTTP %s: %s' % (code, st))
        return 1
    print('Robot: %s | pan %s | emosi live: %s'
          % ('DRY-RUN (hanya tercetak di terminal robot, tidak bergerak)' if st.get('dry_run') else 'LIVE (bergerak)',
             'aktif' if st.get('pan_aktif') else 'tidak aktif', ', '.join(st.get('emosi_live') or []) or '-'))
    print()

    hasil = []
    for i, e in enumerate(daftar):
        print('%d. %-9s ... ' % (i + 1, nama[e]), end='', flush=True)
        t = time.perf_counter()
        try:
            for _ in range(5):                      # robot masih jeda/sibuk: tunggu lalu coba lagi
                code, r = kirim(url, token, 'POST', '/gesture',
                                dict(event_id=uuid.uuid4().hex[:16], emotion=e, confidence=0.9))
                if code != 409:
                    break
                time.sleep(1.0)
        except Exception as err:
            print('GAGAL (%s)' % err)
            hasil.append((nama[e], 'gagal'))
            break
        dt = time.perf_counter() - t
        status = r.get('status', '')
        if e == 'neutral':
            ok = code == 422 and status == 'neutral_no_gesture'
            print('robot diam (benar)' if ok else 'HTTP %s %s' % (code, status))
        elif code == 200:
            print('%s, %.1f s  [%s]' % (r.get('gesture', ''), dt, status))
        else:
            print('HTTP %s %s' % (code, status))
            if code in (500, 503):
                print('   Node berhenti setelah error. Lihat terminal robot, lalu jalankan ulang node.')
                hasil.append((nama[e], status))
                break
        hasil.append((nama[e], status))
        if i + 1 < len(daftar) and e != 'neutral':
            time.sleep(a.jeda)
    print()
    berhasil = sum(s in ('dry_run_done', 'command_sequence_done', 'neutral_no_gesture') for _, s in hasil)
    print('Selesai: %d dari %d sesuai harapan.' % (berhasil, len(daftar)))
    return 0 if berhasil == len(daftar) else 1


if __name__ == '__main__':
    sys.exit(main())
