"""Small PDF layout shared by the project reports."""
from io import BytesIO
from pathlib import Path
import os
from xml.sax.saxutils import escape

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.work/matplotlib'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

INK = '#24231f'
ACCENT = '#78604c'
GREY = '#aaa69c'
PALE = '#dedbd3'

def fonts():
    windows = Path('C:/Windows/Fonts')
    if (windows / 'georgia.ttf').is_file():
        files = [windows / name for name in ['georgia.ttf', 'georgiab.ttf', 'georgiai.ttf']]
        family = 'Georgia'
    else:
        folder = Path(matplotlib.get_data_path()) / 'fonts/ttf'
        files = [folder / name for name in ['DejaVuSerif.ttf', 'DejaVuSerif-Bold.ttf', 'DejaVuSerif-Italic.ttf']]
        family = 'DejaVu Serif'
    for label, path in zip(['Report', 'Report-Bold', 'Report-Italic'], files):
        pdfmetrics.registerFont(TTFont(label, str(path)))
        font_manager.fontManager.addfont(str(path))
    pdfmetrics.registerFontFamily('Report', normal='Report', bold='Report-Bold', italic='Report-Italic', boldItalic='Report-Bold')
    plt.rcParams.update({'font.family': family, 'font.size': 10.5, 'axes.titlesize': 11,
                         'axes.labelsize': 10.5, 'axes.unicode_minus': False, 'figure.facecolor': 'white',
                         'axes.edgecolor': GREY, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'savefig.facecolor': 'white'})

fonts()

def number(value, digits=2):
    return f'{float(value):,.{digits}f}'.replace(',', ' ').replace('.', ',')

def plot(height=2.45):
    fig, ax = plt.subplots(figsize=(6.65, height), layout='constrained')
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='both', length=0, pad=6)
    ax.set_axisbelow(True)
    return fig, ax

def bars(labels, values, best=0, xlabel='', digits=2):
    fig, ax = plot()
    positions = list(range(len(labels)))
    ax.barh(positions, values, height=.54, color=[ACCENT if i == best else '#c2bfb7' for i in positions])
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.grid(axis='x', color=PALE, linewidth=.55)
    ax.spines['bottom'].set_visible(False)
    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_xlim(0, max(values) * 1.18)
    for i, value in enumerate(values):
        ax.text(value + max(values) * .018, i, number(value, digits), va='center', fontsize=10)
    return fig

class Report:
    def __init__(self, path, title):
        self.path, self.title = Path(path), title
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = A4[0] - 104
        self.story = []
        self.body = ParagraphStyle('Body', fontName='Report', fontSize=10.4, leading=15.4,
            textColor=colors.HexColor(INK), spaceAfter=9, alignment=TA_LEFT, splitLongWords=False)
        self.heading = ParagraphStyle('Heading', parent=self.body, fontName='Report-Bold',
            fontSize=13.2, leading=17.5, spaceBefore=13, spaceAfter=9, keepWithNext=True)
        self.small = ParagraphStyle('Small', parent=self.body, fontName='Report-Italic', fontSize=8.5,
            leading=12.3, textColor=colors.HexColor('#625f57'), spaceAfter=9)
        self.cell = ParagraphStyle('Cell', parent=self.body, fontSize=8.7, leading=12.1, spaceAfter=0)
        self.header = ParagraphStyle('HeaderCell', parent=self.cell, fontName='Report-Bold')
        self.story.append(Paragraph(escape(title).replace('\n', '<br/>'),
            ParagraphStyle('Title', parent=self.body, fontSize=25, leading=30, spaceAfter=17)))

    def p(self, text):
        self.story.append(Paragraph(escape(text), self.body))

    def h(self, text):
        self.story.append(Paragraph(escape(text), self.heading))

    def note(self, text):
        self.story.append(Paragraph(escape(text), self.small))

    def table(self, headers, rows, widths=None):
        cells = [[Paragraph(escape(str(x)), self.header) for x in headers]]
        cells += [[Paragraph(escape(str(x)), self.cell) for x in row] for row in rows]
        widths = [self.width * w for w in widths] if widths else None
        table = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
        table.setStyle(TableStyle([
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 9),
            ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
            ('LINEBELOW', (0, 0), (-1, 0), .8, colors.HexColor(INK)),
            ('LINEBELOW', (0, 1), (-1, -1), .35, colors.HexColor(PALE)),
        ]))
        self.story.extend([table, Spacer(1, 9)])

    def figure(self, fig, caption=None, height=None):
        buffer = BytesIO()
        fig.savefig(buffer, format='png', dpi=220)
        width_inches, height_inches = fig.get_size_inches()
        plt.close(fig)
        buffer.seek(0)
        target_height = self.width * height_inches / width_inches if height is None else height
        self.story.append(Image(buffer, width=self.width, height=target_height))
        self.story.append(Spacer(1, 5))
        if caption:
            self.note(caption)

    def page(self, heading):
        self.story.append(PageBreak())
        self.h(heading)

    def finish(self):
        def footer(canvas, doc):
            canvas.setFont('Report', 8)
            canvas.setFillColor(colors.HexColor('#77736b'))
            canvas.drawCentredString(A4[0] / 2, 24, str(doc.page))
        doc = SimpleDocTemplate(str(self.path), pagesize=A4, leftMargin=52, rightMargin=52,
            topMargin=43, bottomMargin=42, title=self.title.replace('\n', ' '),
            author='Илья Пашов', pageCompression=1, invariant=1)
        doc.build(self.story, onFirstPage=footer, onLaterPages=footer)
        print(f'Created {self.path.name}', flush=True)
