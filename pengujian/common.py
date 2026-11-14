"""
common.py — definisi bersama untuk skrip pengujian
Tugas Akhir — Hasbi Huda Maulaya (140910220045)

Berisi urutan kelas, nama kelas berbahasa Indonesia, normalisasi label,
aturan keputusan (Persamaan 3.3 + aturan netral), dan gaya grafik.
Tidak membutuhkan torch / ultralytics / librosa.
"""
import numpy as np

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
EMOTIONS_ID = {
    'angry': 'Marah', 'disgust': 'Jijik', 'fear': 'Takut', 'happy': 'Senang',
    'neutral': 'Netral', 'sad': 'Sedih', 'surprise': 'Terkejut',
}
NAMES_ID = [EMOTIONS_ID[e] for e in EMOTIONS]
NEUTRAL = EMOTIONS.index('neutral')
K = len(EMOTIONS)

# Sinonim label dari berbagai dataset (FER+, ExpW, KDEF, RAVDESS, CREMA-D, SAVEE, TESS)
_SYN = {
    'angry': 'angry', 'anger': 'angry', 'ang': 'angry', 'an': 'angry', 'a': 'angry', 'marah': 'angry',
    'disgust': 'disgust', 'disgusted': 'disgust', 'dis': 'disgust', 'di': 'disgust', 'd': 'disgust', 'jijik': 'disgust',
    'fear': 'fear', 'fearful': 'fear', 'fea': 'fear', 'fe': 'fear', 'f': 'fear', 'af': 'fear', 'afraid': 'fear', 'takut': 'fear',
    'happy': 'happy', 'happiness': 'happy', 'hap': 'happy', 'ha': 'happy', 'h': 'happy', 'joy': 'happy', 'senang': 'happy',
    'neutral': 'neutral', 'neu': 'neutral', 'ne': 'neutral', 'n': 'neutral', 'calm': 'neutral', 'netral': 'neutral',
    'sad': 'sad', 'sadness': 'sad', 'sa': 'sad', 'sedih': 'sad',
    'surprise': 'surprise', 'surprised': 'surprise', 'sur': 'surprise', 'su': 'surprise', 'ps': 'surprise',
    'pleasant_surprise': 'surprise', 'pleasant_surprised': 'surprise', 'terkejut': 'surprise',
}


def norm_label(s):
    """Ubah nama label apa pun menjadi indeks EMOTIONS; None jika tidak dikenal (mis. contempt)."""
    if s is None:
        return None
    if isinstance(s, (int, np.integer)):
        return int(s) if 0 <= int(s) < K else None
    t = str(s).strip().lower().replace('-', '_').replace(' ', '_')
    if t.isdigit():
        return int(t) if 0 <= int(t) < K else None
    e = _SYN.get(t)
    return EMOTIONS.index(e) if e else None


def parse_class_order(text):
    """'angry,disgust,...' -> daftar indeks EMOTIONS sesuai urutan keluaran model."""
    names = [x.strip() for x in text.split(',') if x.strip()]
    idx = [norm_label(n) for n in names]
    if len(idx) != K or None in idx or len(set(idx)) != K:
        raise SystemExit(f'Urutan kelas tidak valid: {text}  (harus memuat 7 kelas: {",".join(EMOTIONS)})')
    return idx


def reorder_probs(p_model, model_to_emotion):
    """Susun ulang probabilitas keluaran model ke urutan EMOTIONS."""
    p = np.zeros(K, dtype=np.float64)
    for i, e in enumerate(model_to_emotion):
        p[e] = p_model[i]
    return p


# ------------------------------------------------------------------
# Aturan keputusan (Persamaan 3.3) — divektorkan
# ------------------------------------------------------------------
TYPE_SINGLE, TYPE_COMPOUND, TYPE_UNSURE = 0, 1, 2
TYPE_NAMES = {TYPE_SINGLE: 'tunggal', TYPE_COMPOUND: 'majemuk', TYPE_UNSURE: 'tidak yakin'}


def decide(P, tau=0.20, tau_conf=0.40, neutral_rule=True):
    """
    P: array (N, 7) probabilitas hasil fusi.
    Mengembalikan dict berisi t1, t2, p1, p2, gap, type (0 tunggal, 1 majemuk, 2 tidak yakin)
    dan label tampil (indeks; tidak yakin -> netral).
    Aturan:
      p1 < tau_conf                        -> tidak yakin (ditampilkan Netral)
      p1 >= tau_conf dan gap >= tau        -> tunggal C_top1
      p1 >= tau_conf dan gap <  tau        -> majemuk C_top1 + C_top2
      (neutral_rule) salah satu top-2 netral -> tunggal C_top1
    """
    P = np.asarray(P, dtype=np.float64)
    order = np.argsort(-P, axis=1, kind='stable')
    t1, t2 = order[:, 0], order[:, 1]
    rows = np.arange(len(P))
    p1, p2 = P[rows, t1], P[rows, t2]
    gap = p1 - p2
    typ = np.full(len(P), TYPE_SINGLE)
    comp = gap < tau
    if neutral_rule:
        comp &= (t1 != NEUTRAL) & (t2 != NEUTRAL)
    typ[comp] = TYPE_COMPOUND
    typ[p1 < tau_conf] = TYPE_UNSURE
    shown = np.where(typ == TYPE_UNSURE, NEUTRAL, t1)
    return dict(t1=t1, t2=t2, p1=p1, p2=p2, gap=gap, type=typ, shown=shown)


def pair_name(a, b):
    """Nama emosi majemuk tanpa memandang urutan, mis. 'Senang-Terkejut'."""
    a, b = sorted((int(a), int(b)))
    return f'{NAMES_ID[a]}-{NAMES_ID[b]}'


# ------------------------------------------------------------------
# Gaya grafik (untuk dicetak di laporan: latar putih, garis tipis)
# ------------------------------------------------------------------
INK = '#0b0b0b'
INK2 = '#52514e'
GRID = '#e4e3df'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']   # biru, oranye, aqua, kuning
SEQ_BLUE = ['#fcfcfb', '#cde2fb', '#86b6ef', '#3987e5', '#256abf', '#184f95', '#0d366b']


def mpl_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'axes.titlecolor': INK,
        'xtick.color': INK2, 'ytick.color': INK2,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
        'legend.frameon': False, 'figure.dpi': 100, 'savefig.dpi': 200,
        'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
    })
    return plt


def plot_confusion(cm, title, path, names=NAMES_ID):
    """Confusion matrix dinormalisasi per baris (persen) + jumlah sampel."""
    plt = mpl_style()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('seqblue', SEQ_BLUE)
    cm = np.asarray(cm, dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0) * 100
    n = len(names)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.grid(False)
    im = ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
    for i in range(n):
        for j in range(n):
            v = pct[i, j]
            col = 'white' if v >= 55 else INK
            ax.text(j, i - 0.12, f'{v:.1f}%'.replace('.', ','), ha='center', va='center', fontsize=8.5, color=col,
                    fontweight='bold' if i == j else 'normal')
            ax.text(j, i + 0.22, f'{int(cm[i, j])}', ha='center', va='center', fontsize=6.5,
                    color=col if v >= 55 else INK2)
    ax.set_xticks(range(n), names, rotation=35, ha='right')
    ax.set_yticks(range(n), names)
    ax.set_xlabel('Kelas prediksi')
    ax.set_ylabel('Kelas sebenarnya')
    ax.set_title(title, fontsize=11, loc='left')
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label('Persentase per baris (%)', color=INK2)
    cb.outline.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def fmt_pct(x, nd=2):
    """0.6976 -> '69,76%' (desimal koma seperti di laporan)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '-'
    return f'{x * 100:.{nd}f}%'.replace('.', ',')


def fmt_num(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '-'
    return f'{x:.{nd}f}'.replace('.', ',')
