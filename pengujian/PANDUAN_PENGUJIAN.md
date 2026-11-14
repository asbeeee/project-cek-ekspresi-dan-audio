# Panduan Pengujian

Skrip di folder ini menghasilkan angka, tabel, dan gambar untuk BAB V. Keempat berkas `.py` harus berada dalam satu folder karena saling memakai `common.py`.

| Berkas | Fungsi | Mengisi |
|---|---|---|
| `eval_offline.py` | Evaluasi luring pada data validasi dan uji | 5.2.1–5.2.4, ablasi untuk 5.2.7 |
| `session_logger.py` | Pencatat per frame, dipasang di server laptop | data untuk uji real-time |
| `analyze_session.py` | Mengolah log uji real-time | 5.2.5–5.2.7, Tabel 5.8 baris 3–7 dan 9, kolom hasil PW-03..09 dan PS-03..09 |
| `common.py` | Urutan kelas, aturan keputusan Persamaan (3.3), gaya grafik | – |

Pasang dependensi pada lingkungan Python yang sama dengan saat pelatihan:

```
pip install ultralytics torch librosa soundfile scikit-learn matplotlib opencv-python
```

---

## A. Evaluasi luring

### 1. Prediksi model wajah

Folder data wajah memakai struktur YOLO, yaitu `data/val/<kelas>/*.jpg` dan `data/test/<kelas>/*.jpg`. Nama folder kelas boleh `angry`, `anger`, `AN`, dan sejenisnya. Folder `contempt` otomatis dilewati.

```
python eval_offline.py predict-visual --model "E:\...\best.pt" --data "E:\...\dataset_wajah" --split val  --out pred_penutur\visual_val.csv
python eval_offline.py predict-visual --model "E:\...\best.pt" --data "E:\...\dataset_wajah" --split test --out pred_penutur\visual_test.csv
```

Citra diubah ke grayscale terlebih dahulu, sama seperti pada pipeline. Tambahkan `--no-grayscale` bila pelatihan memakai citra berwarna. Tambahkan `--device 0` bila ada GPU. Skrip juga mengukur waktu inferensi satu citra dan menyimpannya ke `visual_test.timing.json`.

### 2. Prediksi model suara

Ada tiga cara memberi data. Pilih salah satu.

- **Manifest CSV** (paling disarankan, terutama untuk pembagian per penutur): kolom `path,label,split,speaker`. Kolom `split` berisi `train`, `val`, atau `test`. Path boleh relatif terhadap letak CSV atau terhadap `--audio-root`.
- **Folder per kelas**: `--data "E:\...\suara"`, dengan struktur `suara/test/<kelas>/*.wav`.
- **MFCC yang sudah diekstrak**: `--features X_test.npy --labels y_test.npy`.

```
python eval_offline.py predict-audio --model "E:\...\best_audio_cnn_penutur.pt" --manifest split_penutur.csv --split val  --out pred_penutur\audio_val.csv
python eval_offline.py predict-audio --model "E:\...\best_audio_cnn_penutur.pt" --manifest split_penutur.csv --split test --out pred_penutur\audio_test.csv
```

Dua hal yang harus sama dengan skrip pelatihan:

- **Urutan kelas keluaran.** Bawaan skrip adalah `angry,disgust,fear,happy,neutral,sad,surprise`. Bila pelatihan memakai urutan lain (misalnya dari `LabelEncoder.classes_` atau dictionary sendiri), tulis urutan itu: `--audio-classes neutral,happy,sad,angry,fear,disgust,surprise`.
- **Normalisasi MFCC.** Tambahkan `--mfcc-norm` hanya bila pelatihan menormalkan MFCC per koefisien. Di `fusion.py` baris normalisasi dikomentari, jadi bawaannya tanpa normalisasi.

**Pemeriksaan cepat:** akurasi `audio_test` harus kembali mendekati 47,78% (per penutur) atau 64,19% (per berkas), dan `visual_test` mendekati 69,76%. Bila jauh berbeda, urutan kelas atau normalisasinya belum cocok.

### 3. Analisis

```
python eval_offline.py analyze --pred pred_penutur --out hasil_penutur --tag "audio per penutur"
python eval_offline.py analyze --pred pred_berkas  --out hasil_berkas  --tag "audio per berkas"
```

Untuk konfigurasi per berkas, jalankan langkah 2 dengan model dan manifest per berkas ke folder `pred_berkas`. Salin `visual_val.csv` dan `visual_test.csv` ke folder tersebut karena model wajahnya sama.

Isi folder hasil:

| Berkas | Dipakai di |
|---|---|
| `ringkasan.md` | semua tabel siap salin, dengan desimal koma |
| `laporan_visual_test.csv`, `cm_visual_test.png` | 5.2.1: tabel per kelas dan confusion matrix model wajah |
| `laporan_audio_test.csv`, `cm_audio_test.png` | 5.2.2: tabel per kelas dan confusion matrix model suara |
| `sapuan_alpha.csv`, `sapuan_alpha.png`, `cm_fusi_test.png` | 5.2.3: grafik sapuan α dan hasil penggabungan |
| `sapuan_tau.csv`, `sapuan_tau.png`, `sapuan_tau_conf.csv`, `pasangan_majemuk.csv` | 5.2.4: keputusan tunggal, majemuk, dan tidak yakin |
| baris "Visual saja" dan "Audio saja" di `ringkasan.md` | ablasi α = 1 dan α = 0 untuk 5.2.7 |

**Perbedaan dengan angka lama.** Nilai α sekarang dipilih pada data validasi, lalu dipakai sekali pada data uji. Pemasangan wajah–suara diulang lima kali dengan pengacakan berbeda, lalu dirata-ratakan. Hasilnya bisa sedikit berbeda dari 76,19% dan 83,84% yang dahulu dipilih langsung pada data uji. Angka baru inilah yang lebih kuat dipertahankan saat sidang. `ringkasan.md` tetap mencantumkan α terbaik pada data uji sebagai pembanding.

**Emosi majemuk.** Dataset tidak memiliki label majemuk, sehingga skrip tidak menghitung F1-score kombinasi emosi. Yang dilaporkan adalah porsi tiap jenis keputusan, akurasi keputusan tunggal, dan seberapa sering pasangan majemuk memuat label sebenarnya. Bila akurasi keputusan tunggal lebih tinggi daripada akurasi top-1 biasa, keputusan majemuk terbukti muncul pada kasus yang ambigu. F1-score kombinasi baru bisa diukur pada uji real-time dengan peragaan majemuk (bagian B).

---

## B. Pemasangan pencatat di server

**Sudah terpasang di `fusion_webcam.py` (14 November 2026)** - tidak perlu dipasang manual lagi. Pencatat menyala dengan `--log` atau otomatis bila `--peserta` diisi, log masuk ke `log_pengujian/` di root repo, tombol `a`/`z`/`t`/`g` dikunci selama mencatat, dan kejadian kamera putus/tersambung tercatat otomatis. Contoh satu sesi:

```
python fusion_webcam.py --camera_url "http://192.168.50.10:8080/stream?topic=/camera/image_raw&type=ros_compressed" --peserta P01 --sesi S1 --jarak 0.5 --cahaya terang --lux 620
python fusion_webcam.py --camera_url "http://192.168.50.10:8080/stream?topic=/camera/image_raw&type=ros_compressed" --peserta P01 --sesi S6 --jarak 1.0 --cahaya terang --mode visual
```

Bila `--web_url` dipakai, log pengiriman ke aplikasi HP ditulis sebagai `_kirim.csv`; `analyze_session.py` melewatinya.

Contoh di bawah ini adalah catatan pemasangan aslinya, memakai nama variabel dari `fusion_realtime.py` (nama lama).

```python
import argparse
from session_logger import SessionLogger, add_logger_args

def main():
    global ALPHA, TAU
    ap = argparse.ArgumentParser()
    add_logger_args(ap)                                   # --peserta --sesi --jarak --cahaya --lux --bising --snr --mode
    args = ap.parse_args()
    ALPHA = SessionLogger.mode_alpha(args.mode, ALPHA)    # --mode visual -> α = 1, --mode audio -> α = 0
    log = SessionLogger.from_args(args, alpha=ALPHA, tau=TAU, tau_conf=TAU_CONF)
    ...
    try:
        while True:
            frame = ...                                   # frame dari robot (atau cap.read())
            t_recv = log.now()                            # 1) catat waktu frame diterima
            face_box = detect_largest_face(face_detector, frame)
            visual_updated = False
            if face_box is not None:
                ...
                last_p_visual = results[0].probs.data.cpu().numpy()
                visual_updated = True
            ...
            p_final = decision_level_fusion(p_visual, p_audio, ALPHA)
            result = compound_emotion_decision(p_final, TAU, TAU_CONF)
            frame = draw_overlay(...)
            frame = log.draw_hud(frame)                   # 2) status REC dan label benar di pojok
            cv2.imshow('...', frame)
            log.log(t_recv, face_box, p_visual, p_audio, p_final, result, fps,      # 3) setelah imshow
                    alpha=ALPHA, tau=TAU, visual_updated=visual_updated,
                    connected=robot_terhubung, audio_source='robot', audio_level=worker.audio_level)
            key = cv2.waitKey(1) & 0xFF
            log.handle_key(key)                           # 4) tombol 0–7, h, j, k, l, m
            if key == ord('q'):
                break
            ...
    finally:
        log.close()                                       # 5) tutup berkas
```

Pada bagian WebSocket, catat kejadian koneksi agar uji KD-06 dan keandalan terekam otomatis:

```python
log.event('putus', 'klien robot terputus')      # saat koneksi lepas
log.event('tersambung', 'klien robot kembali')  # saat tersambung lagi
```

Catatan:

- Tombol `h`, `j`, `k`, `l`, `m`, dan `0`–`7` dipakai pencatat. Periksa agar tidak bentrok dengan tombol lain di `laptop_server.py`.
- Jangan mengubah α atau τ dengan tombol `a`/`z`/`t`/`g` di tengah sesi. Satu sesi harus satu konfigurasi.
- Log hanya berisi angka: tidak ada citra maupun suara yang disimpan. Hal ini sesuai dengan isi lembar persetujuan peserta.
- Latensi diukur dari frame diterima di laptop sampai hasil tampil, sesuai Tabel 2.2. Waktu kirim jaringan dari robot belum termasuk.

Contoh menjalankan satu sesi:

```
python laptop_server.py --peserta P01 --sesi S1 --jarak 0.5 --cahaya terang --lux 620
python laptop_server.py --peserta P01 --sesi S6 --jarak 1.0 --cahaya terang --mode visual
```

Saat peserta mulai memperagakan, operator menekan tombol emosinya (misalnya `4` untuk Senang). Tekan `0` saat jeda.

---

## C. Analisis uji real-time

```
python analyze_session.py log_pengujian --out hasil_realtime
```

`--settle 1.0` (bawaan) membuang 1 detik pertama setelah label diganti. Penyangga audio berdurasi 3 detik, jadi untuk sesi `--mode audio` sebaiknya pakai `--settle 2`.

| Berkas | Dipakai di |
|---|---|
| `ringkasan_realtime.md` | semua tabel siap salin |
| tabel "5.2.5" | waktu respons dan FPS, termasuk status terhadap target 300 ms dan 30 FPS |
| tabel "5.2.6 dan 5.2.7" dan "Perbandingan terhadap kriteria" | jarak, pencahayaan, kebisingan, satu modalitas, beserta status terhadap target |
| bagian "Keandalan operasi" | Tabel 5.8 baris 9 dan SI-03 |
| bagian "Emosi majemuk yang diperagakan" | Tabel 5.8 baris 3: F1-score kombinasi emosi terhadap label yang diperagakan |
| tabel "Per emosi" | jumlah percobaan benar untuk PW-03..09 (kolom visual) dan PS-03..09 (kolom audio) |
| `cm_realtime.png` | confusion matrix uji real-time |

---

## D. Lembar pengujian

`Lembar_Pengujian_Hasbi.docx` berisi lembar penjelasan dan persetujuan peserta, rencana sesi S1–S8, lembar pencatatan per sesi, dan lembar uji keandalan. Cetak lembar persetujuan rangkap dua untuk setiap peserta dan satu lembar pencatatan untuk setiap sesi. Setelah diisi, lembar tersebut dapat dipindai untuk Lampiran D.
