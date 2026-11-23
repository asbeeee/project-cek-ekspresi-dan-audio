#!/usr/bin/env python3
"""
web_fusion.py - jalankan aplikasi web Fazhri (backend + tampilan) dan fusion_webcam.py sekaligus
Tugas Akhir - Hasbi Huda Maulaya (140910220045)

    python web_fusion.py                  webcam laptop + aplikasi web
    python web_fusion.py --robot          kamera robot (192.168.50.10) + aplikasi web
    python web_fusion.py --camera 1       webcam laptop nomor 1
    python web_fusion.py --biarkan        backend dan tampilan tetap menyala setelah fusion ditutup
    python web_fusion.py --buka           sekalian buka tampilan aplikasi di browser laptop
    python web_fusion.py --peserta P01 --sesi S8 ...
                                          argumen lain diteruskan apa adanya ke fusion_webcam.py

Urutannya:
  1. backend aplikasi (npm run server, port 3001); dipakai ulang bila sudah menyala
  2. tampilan aplikasi (npm run dev, port 5173); dipakai ulang bila sudah menyala
  3. fusion_webcam.py --web_url http://127.0.0.1:3001 --web_room demo-ta
Backend dan tampilan dibuka di jendela terminal masing-masing supaya pesannya terlihat.
Setelah fusion ditutup (tombol q), keduanya ikut dimatikan, kecuali --biarkan.
Mikrofon yang disimpan oleh pengujian/cek_mic.py otomatis dipakai (--mic).
"""
import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT.parent / 'Robot-Asistive-Socially-Sign-Language' / 'app-mobile'
ROBOT_URL = 'http://192.168.50.10:8080/stream?topic=/camera/image_raw&type=ros_compressed'
BACKEND_PORT, VITE_PORT = 3001, 5173
WINDOWS = sys.platform.startswith('win')

try:
    sys.stdout.reconfigure(errors='replace')
except Exception:
    pass


def backend_hidup(timeout=1.0):
    try:
        with urlopen(f'http://127.0.0.1:{BACKEND_PORT}/health', timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def port_terbuka(port, timeout=0.5):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex(('127.0.0.1', port)) == 0


def tunggu(cek, detik, pesan):
    t0 = time.time()
    while time.time() - t0 < detik:
        if cek():
            return True
        print(f'\r  {pesan} ({time.time() - t0:4.0f} s)', end='', flush=True)
        time.sleep(0.5)
    print()
    return False


def alamat_lan():
    """Alamat IPv4 laptop selain 127.x (untuk dibuka dari HP)."""
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except Exception:
        pass
    try:                                           # alamat yang dipakai ke internet/Wi-Fi
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('8.8.8.8', 80))
            ips.add(s.getsockname()[0])
    except Exception:
        pass
    return sorted(ip for ip in ips if not ip.startswith('127.'))


def mulai(npm, skrip, judul):
    """Jalankan `npm run <skrip>` di jendela terminal sendiri (Windows) atau di latar belakang."""
    if WINDOWS:
        # cmd /k: jendela tetap terbuka bila npm berhenti, supaya pesan galatnya bisa dibaca
        return subprocess.Popen(['cmd', '/k', f'title {judul} && npm run {skrip}'], cwd=str(APP_DIR),
                                creationflags=subprocess.CREATE_NEW_CONSOLE)
    log = open(ROOT / f'web_{skrip}.log', 'w')
    return subprocess.Popen([npm, 'run', skrip], cwd=str(APP_DIR), stdout=log, stderr=subprocess.STDOUT)


def hentikan(p):
    if p is None or p.poll() is not None:
        return
    if WINDOWS:                                    # npm menyalakan node sebagai anak proses: matikan seluruh pohonnya
        subprocess.run(['taskkill', '/PID', str(p.pid), '/T', '/F'], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    else:
        p.terminate()


def main():
    global APP_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--robot', action='store_true', help='pakai kamera robot, bukan webcam laptop')
    ap.add_argument('--camera_url', default=None, help=f'alamat aliran kamera robot (bawaan: {ROBOT_URL})')
    ap.add_argument('--camera', type=int, default=0, help='nomor webcam laptop (bawaan 0)')
    ap.add_argument('--room', default='demo-ta', help='room aplikasi (bawaan demo-ta)')
    ap.add_argument('--app_dir', default=str(APP_DIR), help='folder app-mobile milik Fazhri')
    ap.add_argument('--biarkan', action='store_true', help='jangan matikan backend/tampilan setelah selesai')
    ap.add_argument('--buka', action='store_true', help='buka tampilan aplikasi di browser laptop')
    a, extra = ap.parse_known_args()
    app_dir = Path(a.app_dir)
    APP_DIR = app_dir
    if not (APP_DIR / 'package.json').exists():
        print(f'Folder aplikasi tidak ditemukan: {APP_DIR}\nIsi dengan --app_dir "<folder app-mobile>".')
        return 1
    npm = shutil.which('npm.cmd') or shutil.which('npm')
    if not npm:
        print('npm tidak ditemukan. Pasang Node.js (https://nodejs.org) lalu buka ulang terminal.')
        return 1
    if not (APP_DIR / 'node_modules').exists():
        if input('node_modules belum ada. Jalankan "npm install" sekarang? [Y/n]: ').strip().lower() == 'n':
            return 1
        subprocess.run([npm, 'install'], cwd=str(APP_DIR))

    proses = []
    try:
        # 1) backend
        if backend_hidup():
            print(f'[1/3] Backend aplikasi sudah menyala di port {BACKEND_PORT}, dipakai ulang.')
        else:
            print('[1/3] Menyalakan backend aplikasi (npm run server)...')
            proses.append(mulai(npm, 'server', 'Backend aplikasi - port 3001'))
            if not tunggu(backend_hidup, 20, 'menunggu backend'):
                print('Backend tidak merespons. Lihat pesan di jendela "Backend aplikasi".')
                return 1
            print(f'\r  backend siap di http://127.0.0.1:{BACKEND_PORT}            ')

        # 2) tampilan
        if port_terbuka(VITE_PORT):
            print(f'[2/3] Tampilan aplikasi sudah menyala di port {VITE_PORT}, dipakai ulang.')
        else:
            print('[2/3] Menyalakan tampilan aplikasi (npm run dev)...')
            proses.append(mulai(npm, 'dev', 'Tampilan aplikasi - Vite'))
            if not tunggu(lambda: port_terbuka(VITE_PORT), 40, 'menunggu tampilan'):
                print(f'Port {VITE_PORT} belum terbuka. Mungkin Vite memakai port lain; lihat jendela '
                      '"Tampilan aplikasi" untuk alamat Network-nya.')
            else:
                print(f'\r  tampilan siap di http://localhost:{VITE_PORT}            ')

        print('\nBuka di HP (HP dan laptop harus satu jaringan):')
        for ip in alamat_lan():
            catatan = '   <- kabel robot, bukan untuk HP' if ip.startswith('192.168.50.') else ''
            print(f'  http://{ip}:{VITE_PORT}/?socketUrl=http://{ip}:{BACKEND_PORT}{catatan}')
        print(f'Room: {a.room}. Bila HP tidak bisa membuka alamat itu, izinkan Node.js di Windows Firewall '
              '(jaringan Private).')
        if a.buka:
            webbrowser.open(f'http://localhost:{VITE_PORT}/?socketUrl=http://localhost:{BACKEND_PORT}')

        # 3) fusion
        cmd = [sys.executable, str(ROOT / 'fusion_webcam.py'),
               '--web_url', f'http://127.0.0.1:{BACKEND_PORT}', '--web_room', a.room]
        if a.robot or a.camera_url:
            cmd += ['--camera_url', a.camera_url or ROBOT_URL]
        else:
            cmd += ['--camera', str(a.camera)]
        mic_json = ROOT / 'pengujian' / 'mic.json'
        if mic_json.exists() and '--mic' not in extra and '--no_speech' not in extra:
            try:
                mic = json.loads(mic_json.read_text(encoding='utf-8'))
                cmd += ['--mic', str(mic['device'])]
                print(f'Mikrofon: {mic.get("nama", mic["device"])} (dari cek_mic.py)')
            except Exception:
                pass
        cmd += extra
        print('\n[3/3] ' + ' '.join(f'"{c}"' if ' ' in c or '&' in c else c for c in cmd))
        print('Tekan q di jendela fusion untuk selesai.\n')
        return subprocess.run(cmd, cwd=str(ROOT)).returncode
    except KeyboardInterrupt:
        print('\nDihentikan.')
        return 0
    finally:
        if proses and not a.biarkan:
            print('Mematikan backend dan tampilan aplikasi...')
            for p in proses:
                hentikan(p)
        elif proses:
            print('Backend dan tampilan aplikasi dibiarkan menyala (--biarkan).')


if __name__ == '__main__':
    sys.exit(main())
