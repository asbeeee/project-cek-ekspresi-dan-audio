#!/usr/bin/env python3
"""
cek_lengan.py - pemeriksaan untuk merancang gerakan lengan (HANYA MEMBACA)
Tugas Akhir - Hasbi Huda Maulaya (140910220045)

Tidak membuka driver servo dan tidak menggerakkan robot. Yang dibaca:
  1. daftar action group bawaan
  2. nama sendi -> nomor ID servo (dari source/config AiNex)
  3. fungsi MotionManager yang tersedia
  4. isi beberapa action group (posisi servo tiap frame), supaya terlihat
     servo mana yang menggerakkan lengan kanan/kiri dan ke arah mana

    python3 /home/ubuntu/ainex_emotion_gesture/scripts/cek_lengan.py > cek_lengan.txt
"""
import ast
from pathlib import Path
import re
import sqlite3

ROOT = Path('/home/ubuntu')
AG = ROOT / 'software/ainex_controller/ActionGroups'
SRC = ROOT / 'ros_ws/src'
MANAGER = SRC / 'ainex_driver/ainex_kinematics/src/ainex_kinematics/motion_manager.py'

print('=== 1. Action group bawaan ===')
names = sorted(p.stem for p in AG.glob('*.d6a'))
print(', '.join(names) if names else 'TIDAK ADA di %s' % AG)

print('\n=== 2. Nama sendi -> ID servo ===')
kunci = re.compile(r'sho_pitch|sho_roll|el_pitch|el_yaw|gripper|head_pan|head_tilt')
shown = 0
if SRC.is_dir():
    for path in sorted(SRC.rglob('*')):
        if path.suffix not in ('.yaml', '.yml', '.py', '.json') or not path.is_file():
            continue
        try:
            lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
        except OSError:
            continue
        hit = [(i, l.strip()) for i, l in enumerate(lines, 1) if kunci.search(l)]
        if hit:
            print('--- %s' % path)
            for i, l in hit[:30]:
                print('  %d: %s' % (i, l[:160]))
                shown += 1
        if shown >= 150:
            print('  (dipotong)')
            break
else:
    print('TIDAK ADA', SRC)

print('\n=== 3. MotionManager ===')
if MANAGER.is_file():
    source = MANAGER.read_text(encoding='utf-8')
    lines = source.splitlines()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef):
            print(lines[node.lineno - 1].strip())
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name in ('set_servos_position', 'run_action', 'get_servos_position'):
            print('\n' + '\n'.join(lines[node.lineno - 1:node.end_lineno]))
else:
    print('TIDAK ADA', MANAGER)

print('\n=== 4. Isi action group ===')
pilih = [n for n in names if re.search(r'stand|ready|wave|greet|hand|bow|clap|hug|cheer|raise', n, re.I)][:10]
for n in pilih:
    path = AG / (n + '.d6a')
    try:
        with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
            tabel = [t for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            if 'ActionGroup' not in tabel:
                print('--- %s: tabel %s' % (n, tabel))
                continue
            kolom = [c[1] for c in db.execute('PRAGMA table_info(ActionGroup)')]
            rows = db.execute('SELECT * FROM ActionGroup').fetchall()
    except sqlite3.Error as e:
        print('--- %s: gagal dibaca (%s)' % (n, e))
        continue
    print('--- %s: %d frame, kolom %s' % (n, len(rows), ' '.join(kolom)))
    if not rows:
        continue
    servo = [i for i, k in enumerate(kolom) if k.lower().startswith('servo')]
    waktu = [i for i, k in enumerate(kolom) if k.lower() == 'time']
    print('  frame 1 : ' + ' '.join('%s=%s' % (kolom[i].replace('Servo', 's'), rows[0][i]) for i in servo))
    if waktu:
        print('  waktu ms: ' + ' '.join(str(r[waktu[0]]) for r in rows[:20]))
    for i in servo:
        v = [r[i] for r in rows]
        if max(v) - min(v) > 5:
            print('  %-8s berubah: %s' % (kolom[i], ' '.join(str(x) for x in v[:20])))
