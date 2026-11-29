"""
docx_mini.py - penulis berkas Word (.docx) kecil tanpa pustaka tambahan
Tugas Akhir - Hasbi Huda Maulaya (140910220045)

Dipakai oleh draf_paragraf.py, lampiran_d.py, dan lampiran_ab.py supaya keluarannya
bisa langsung dibuka dan disalin di Word. Format halaman mengikuti laporan:
A4, margin kiri 4 cm dan sisi lain 3 cm, Times New Roman 12.

Penanda dalam teks paragraf:
  *miring*        huruf miring (istilah asing)
  [[bagian]]      stabilo kuning (bagian yang harus diisi atau diperiksa manual)
"""
import re
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

LEBAR_TEKS = 7937          # dxa: 21 cm - 4 cm - 3 cm
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')


def _run(text, italic=False, bold=False, hl=False, font=None, sz=None):
    rpr = ''
    if font:
        rpr += f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
    if bold:
        rpr += '<w:b/><w:bCs/>'
    if italic:
        rpr += '<w:i/><w:iCs/>'
    if sz:
        rpr += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    if hl:
        rpr += '<w:highlight w:val="yellow"/>'
    rpr = f'<w:rPr>{rpr}</w:rPr>' if rpr else ''
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def _markup(text, sz=None, bold=False):
    out = []
    for part in re.split(r'(\[\[.*?\]\])', text):
        if not part:
            continue
        hl = part.startswith('[[') and part.endswith(']]')
        inner = part[2:-2] if hl else part
        for k, seg in enumerate(re.split(r'\*', inner)):
            if seg:
                out.append(_run(seg, italic=bool(k % 2), hl=hl, sz=sz, bold=bold))
    return ''.join(out)


class Dokumen:
    def __init__(self):
        self.body = []
        self.media = []                  # (nama, bytes)

    # ---------------- paragraf ----------------
    def judul(self, teks, tingkat=1):
        sz = {0: 28, 1: 24, 2: 24}.get(tingkat, 24)
        jc = '<w:jc w:val="center"/>' if tingkat == 0 else ''
        self.body.append(f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120"/>{jc}</w:pPr>'
                         f'{_markup(teks, sz=sz, bold=True)}</w:p>')

    def paragraf(self, teks, menjorok=True, rata='both', sz=None, spasi=360, sebelum=0, sesudah=120):
        ind = '<w:ind w:firstLine="720"/>' if menjorok else ''
        self.body.append(f'<w:p><w:pPr><w:spacing w:before="{sebelum}" w:after="{sesudah}" w:line="{spasi}" '
                         f'w:lineRule="auto"/>{ind}<w:jc w:val="{rata}"/></w:pPr>{_markup(teks, sz=sz)}</w:p>')

    def keterangan(self, teks):
        """Teks kecil abu-abu (catatan untuk penulis, bukan isi laporan)."""
        self.body.append('<w:p><w:pPr><w:spacing w:after="80" w:line="240" w:lineRule="auto"/></w:pPr>'
                         f'<w:r><w:rPr><w:color w:val="666666"/><w:sz w:val="18"/></w:rPr>'
                         f'<w:t xml:space="preserve">{escape(teks)}</w:t></w:r></w:p>')

    def caption(self, teks):
        self.body.append('<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/>'
                         f'</w:pPr>{_markup(teks)}</w:p>')

    def kode(self, baris, sz=16):
        shd = '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>'
        for i, b in enumerate(baris):
            b = b.replace('\t', '    ') or ' '
            sesudah = 120 if i == len(baris) - 1 else 0
            self.body.append(f'<w:p><w:pPr>{shd}<w:spacing w:before="0" w:after="{sesudah}" w:line="240" '
                             f'w:lineRule="auto"/></w:pPr>{_run(b, font="Consolas", sz=sz)}</w:p>')

    def pemisah_halaman(self):
        self.body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    # ---------------- tabel ----------------
    def tabel(self, header, rows, lebar=None, sz=18):
        n = len(header)
        lebar = lebar or [LEBAR_TEKS // n] * n
        bd = ''.join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                     for s in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'))
        x = [f'<w:tbl><w:tblPr><w:tblW w:w="{sum(lebar)}" w:type="dxa"/><w:jc w:val="center"/>'
             f'<w:tblBorders>{bd}</w:tblBorders><w:tblLayout w:type="fixed"/>'
             '<w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar>'
             '</w:tblPr><w:tblGrid>' + ''.join(f'<w:gridCol w:w="{w}"/>' for w in lebar) + '</w:tblGrid>']

        def sel(teks, w, kepala):
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="DCE6F2"/>' if kepala else ''
            jc = 'center' if kepala else 'left'
            return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/>'
                    f'<w:jc w:val="{jc}"/></w:pPr>{_markup(str(teks), sz=sz, bold=kepala)}</w:p></w:tc>')
        x.append('<w:tr><w:trPr><w:tblHeader/></w:trPr>' + ''.join(sel(h, w, True) for h, w in zip(header, lebar))
                 + '</w:tr>')
        for r in rows:
            x.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>' + ''.join(sel(c, w, False) for c, w in zip(r, lebar))
                     + '</w:tr>')
        x.append('</w:tbl>')
        self.body.append(''.join(x))
        self.body.append('<w:p><w:pPr><w:spacing w:after="120"/></w:pPr></w:p>')

    # ---------------- gambar ----------------
    def gambar(self, path, lebar_inci=5.5):
        data = Path(path).read_bytes()
        if data[:8] != b'\x89PNG\r\n\x1a\n':
            raise ValueError('hanya PNG')
        w_px, h_px = struct.unpack('>II', data[16:24])
        nama = f'gambar{len(self.media) + 1}.png'
        self.media.append((nama, data))
        rid = f'rIdG{len(self.media)}'
        cx = int(lebar_inci * 914400)
        cy = int(cx * h_px / w_px)
        i = len(self.media)
        self.body.append(
            '<w:p><w:pPr><w:keepNext/><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{i}" name="Gambar {i}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{i}" name="{nama}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
            '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')

    # ---------------- simpan ----------------
    def simpan(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1701" w:right="1701" '
                'w:bottom="1701" w:left="2268" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>')
        doc = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>'
               + ''.join(self.body) + sect + '</w:body></w:document>')
        styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                  '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                  '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" '
                  'w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'
                  '<w:sz w:val="24"/><w:szCs w:val="24"/><w:lang w:val="id-ID" w:eastAsia="en-US" w:bidi="ar-SA"/>'
                  '</w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="0" w:line="240" '
                  'w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
                  '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/>'
                  '</w:style></w:styles>')
        rels_doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rIdS" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                    'relationships/styles" Target="styles.xml"/>'
                    + ''.join(f'<Relationship Id="rIdG{i}" Type="http://schemas.openxmlformats.org/officeDocument/'
                              f'2006/relationships/image" Target="media/{n}"/>'
                              for i, (n, _) in enumerate(self.media, 1))
                    + '</Relationships>')
        ct = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
              '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
              '<Default Extension="xml" ContentType="application/xml"/>'
              '<Default Extension="png" ContentType="image/png"/>'
              '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.'
              'wordprocessingml.document.main+xml"/>'
              '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.'
              'wordprocessingml.styles+xml"/></Types>')
        rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
                'officeDocument" Target="word/document.xml"/></Relationships>')
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr('[Content_Types].xml', ct)
            z.writestr('_rels/.rels', rels)
            z.writestr('word/document.xml', doc)
            z.writestr('word/styles.xml', styles)
            z.writestr('word/_rels/document.xml.rels', rels_doc)
            for n, data in self.media:
                z.writestr(f'word/media/{n}', data)
        return path
