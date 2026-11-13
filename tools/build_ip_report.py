"""Combined WP-1..WP-4 progress report for the advisor (Turkish, .docx).

Usage: uv run --with python-docx python tools/build_ip_report.py [output.docx]
Numbers come from results/ (baseline grids, HPO, final runs) so the report stays in sync with the
experiments. The WP-4 section reports progress while the search is running and results once done.
"""

import datetime
import json
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

TEZ = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/Docs/YL/TEZ"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else TEZ / "IP1-4_Ilerleme_Raporu.docx"
FONT = "Times New Roman"
DATE = datetime.date.today().strftime("%d.%m.%Y")
TITLE = (
    "Derin Öğrenme Mimarilerinin C-MAPSS Veri Seti Üzerinde Kalan Faydalı Ömür Tahmini için "
    "Karşılaştırmalı Analizi"
)
REPO = "github.com/mahiruslu/cmapss-rul-benchmark (özel depo)"
ORDER = ["cnn", "lstm", "bilstm", "gru", "tcn", "cnn_lstm", "transformer"]
NAMES = {
    "cnn": "CNN",
    "lstm": "LSTM",
    "bilstm": "Bi-LSTM",
    "gru": "GRU",
    "tcn": "TCN",
    "cnn_lstm": "CNN-LSTM",
    "transformer": "Transformer",
}
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

g17 = pd.read_csv("results/baseline/grid.csv")
g14 = pd.read_csv("results/baseline_14feat/grid.csv")

# ---- WP-4 state
HPO = Path("results/hpo")
best_cfg = {}
for m in ORDER:
    for s_ in SUBSETS:
        bp = HPO / "best" / f"{m}_{s_}.json"
        if bp.exists():
            best_cfg[(m, s_)] = json.loads(bp.read_text())
hpo_trials = 0
for db in sorted((HPO / "db").glob("*.db")):  # live progress, also for studies still running
    import optuna

    from rulbench.hpo import finished_trials

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    hpo_trials += finished_trials(optuna.load_study(study_name=db.stem, storage=f"sqlite:///{db}"))
hpo_done = len(best_cfg) == 28 and all(b.get("n_trials", 0) >= 50 for b in best_cfg.values())
fin_path = Path("results/final/grid.csv")
rt_path = Path("results/final_retrain/grid.csv")
rt = pd.read_csv(rt_path) if rt_path.exists() else None
fin = pd.read_csv(fin_path) if fin_path.exists() else None
n_final = 0 if fin is None else len(fin)
WP4_DONE = hpo_done and n_final >= 84  # first full round of HPO + final runs finished
# WP-4 runs until January 2027 in the proposal schedule; it is reported as ongoing until the
# protocol decisions are approved by the advisor and the results are verified.
WP4_CLOSED = False
WP4_REMAINING = [
    "Nihai eğitim protokolü (erken durdurmalı eğitim, A6) ve 14 öznitelik kararlarının danışman onayıyla "
    "kesinleştirilmesi.",
    "Onaya bağlı olarak gerekirse nihai eğitimlerin yeniden koşulması.",
    "Sonuçların doğrulanması: tohumlar arası değişkenliği yüksek durumların (ör. Bi-LSTM FD003) ve "
    "yakınsamayan çalışmaların (ör. CNN FD001) incelenmesi.",
]
hpo_sum = pd.read_csv(HPO / "summary.csv") if (HPO / "summary.csv").exists() else None


def tr(x, nd=2):
    s = f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "−")


# ---- Turkish suffixes for numbers ("27'sinde", "18'inde", "%37'si")
_UNITS = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]


def _spoken_end(n: int) -> str:
    n = abs(int(n))
    if n == 0:
        return "sıfır"
    if n % 1000 == 0:
        return "bin"
    if n % 100 == 0:
        return "yüz"
    if n % 10 == 0:
        return _TENS[(n % 100) // 10]
    return _UNITS[n % 10]


def poss(n) -> str:
    """Third-person possessive: 27 -> "27'si", 18 -> "18'i", 40 -> "40'ı"."""
    w = _spoken_end(n)
    last_v = [c for c in w if c in "aeıioöuü"][-1]
    v = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[last_v]
    return f"{n}'{'s' if w[-1] in 'aeıioöuü' else ''}{v}"


def loc(n) -> str:
    """Possessive + locative: 27 -> "27'sinde", 18 -> "18'inde", 22 -> "22'sinde"."""
    p_ = poss(n)
    return p_ + ("nde" if p_[-1] in "iü" else "nda")


def piv(df, v):
    return df.pivot(index="model", columns="subset", values=v).loc[ORDER, SUBSETS]


# ------------------------------------------------------------------ docx helpers
def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


d = docx.Document()
st = d.styles["Normal"]
st.font.name = FONT
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.15
for s in d.sections:
    s.left_margin = s.right_margin = Cm(2.5)
    s.top_margin = s.bottom_margin = Cm(2.0)


def h(text, size=12, before=8):
    p = d.add_paragraph()
    r = p.add_run(text)
    r.bold, r.font.size, r.font.name = True, Pt(size), FONT
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.keep_with_next = True


def para(text, bold_prefix=None, italic=False, size=None):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold, r.font.name = True, FONT
    r = p.add_run(text)
    r.font.name, r.italic = FONT, italic
    if size:
        r.font.size = Pt(size)


def bullets(items):
    for it in items:
        p = d.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if isinstance(it, tuple):
            r = p.add_run(it[0])
            r.bold, r.font.name = True, FONT
            it = it[1]
        r = p.add_run(it)
        r.font.name = FONT


STATUS = {
    "Tamamlandı": "E2EFDA",
    "Uygulandı": "E2EFDA",
    "Kısmen": "FFF2CC",
    "Bekliyor": "FCE4D6",
    "Gecikmeli": "FCE4D6",
}


def table(header, rows, widths=None, status_col=None, size=10):
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    for j, x in enumerate(header):
        c = t.cell(0, j)
        c.text = ""
        r = c.paragraphs[0].add_run(x)
        r.bold, r.font.size, r.font.name = True, Pt(size), FONT
        shade(c, "D9E2F3")
    for i, row in enumerate(rows, 1):
        for j, x in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            r = c.paragraphs[0].add_run(str(x))
            r.font.size, r.font.name = Pt(size), FONT
            if status_col is not None and j == status_col:
                for k, col in STATUS.items():
                    if str(x).startswith(k):
                        shade(c, col)
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Cm(w)
    d.add_paragraph()


def page_break():
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ------------------------------------------------------------------ header
for line, size in (
    ("T.C. SELÇUK ÜNİVERSİTESİ – FEN BİLİMLERİ ENSTİTÜSÜ", 11),
    ("Bilgisayar Mühendisliği Anabilim Dalı", 11),
    ("TEZ ÇALIŞMASI İLERLEME RAPORU", 13),
    ("İş Paketleri İP-1 – İP-4", 12),
):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(line)
    r.bold, r.font.size, r.font.name = True, Pt(size), FONT
info = [
    ("Öğrenci", "Muammer Mahir USLU (248273001013)"),
    ("Danışman", "Doç. Dr. Ahmet Cevahir ÇINAR"),
    ("Tez başlığı", TITLE),
    ("Kapsanan iş paketleri", "İP-1 (1. ay), İP-2 (2. ay), İP-3 (3.–4. aylar), İP-4 (5.–8. aylar)"),
    ("Öneriye göre planlanan dönem", "Haziran 2026 – Ocak 2027"),
    ("Rapor tarihi", DATE),
    ("Kod ve deney kayıtları", REPO),
]
t = d.add_table(rows=len(info), cols=2)
t.style = "Table Grid"
for i, (k, v) in enumerate(info):
    a, b = t.cell(i, 0), t.cell(i, 1)
    a.text = b.text = ""
    r = a.paragraphs[0].add_run(k)
    r.bold, r.font.size, r.font.name = True, Pt(10), FONT
    shade(a, "F2F2F2")
    r = b.paragraphs[0].add_run(v)
    r.font.size, r.font.name = Pt(10), FONT
    a.width, b.width = Cm(4.5), Cm(11.5)
d.add_paragraph()

# ------------------------------------------------------------------ 0. summary
h("1. Genel durum")
table(
    ["İş paketi", "Planlanan", "Durum", "Ana çıktılar"],
    [
        [
            "İP-1 Literatür güncelleme ve deneysel altyapı",
            "Haziran 2026",
            "Tamamlandı",
            "61 kaynaklı literatür tablosu (43 birincil çalışma); ön işleme hattı; Git deposu ve CI; Giriş ve Kaynak "
            "Araştırması taslağı",
        ],
        [
            "İP-2 Veri anlama, keşifsel analiz, değerlendirme çerçevesi",
            "Temmuz 2026",
            "Tamamlandı",
            "8 EDA şekli ve sayısal özet; metrik modülü ve birim testleri; sabit motor bazlı veri bölmeleri; Veri ve Yöntem "
            "taslağı",
        ],
        [
            "İP-3 Mimarilerin uyarlanması ve baseline eğitimler",
            "Ağustos–Eylül 2026",
            "Tamamlandı",
            "7 mimarilik model kütüphanesi; 7 × 4 baseline (17 ve 14 öznitelikle iki kez); mimari açıklamaları taslağı",
        ],
        [
            "İP-4 Hiperparametre optimizasyonu ve nihai eğitimler",
            "Ekim 2026 – Ocak 2027",
            "Tamamlandı" if WP4_CLOSED else "Devam ediyor",
            (
                f"İlk tur tamamlandı: {tr(hpo_trials, 0)} HPO denemesi, {n_final} nihai eğitim (ön sonuç). Kalan: "
                "protokol kararlarının onayı, gerekirse yeniden koşum, doğrulama"
                if WP4_DONE
                else f"HPO sürüyor: {tr(hpo_trials, 0)}/1.400 deneme, {n_final}/84 nihai eğitim"
            ),
        ],
    ],
    widths=[4.5, 2.6, 2.2, 6.7],
    status_col=2,
)
para(
    (
        "İP-1–İP-4'ün öneride tanımlanan tüm çıktıları tamamlanmıştır. "
        if WP4_CLOSED
        else "İP-1, İP-2 ve İP-3'ün öneride tanımlanan tüm çıktıları tamamlanmıştır. İP-4 planlanan dönemi "
        "(Ekim 2026 – Ocak 2027) içinde sürmektedir; ilk tur sonuçları Bölüm 5'te verilmiştir. "
    )
    + "İP-1–İP-3'ün kodlama ve deney çalışmalarının büyük kısmı Eylül sonu–Kasım arasında yapıldığından bu iş "
    "paketleri planlanandan geç kapanmıştır. Takvim durumu Bölüm 8'de verilmiştir."
)

# ------------------------------------------------------------------ WP-1
h("2. İP-1 – Literatür Güncelleme ve Deneysel Altyapı Kurulumu", size=12.5, before=12)
para(
    "Tez önerisindeki literatür taramasının güncellenmesi; deneysel çerçevenin Python ve PyTorch ortamında kurulması; "
    "C-MAPSS veri setinin indirilip ön işleme hattının kodlanması; sürüm kontrolü ve yeniden üretilebilirlik "
    "altyapısının hazırlanması.",
    bold_prefix="Hedef: ",
)
table(
    ["Öneride tanımlanan başarı ölçütü", "Durum", "Kanıt / açıklama"],
    [
        [
            "En az 40 birincil kaynağın incelenip karşılaştırmalı tabloda özetlenmesi",
            "Tamamlandı",
            "61 kaynak (43 birincil çalışma, 33'ü C-MAPSS). 18'inin tam metni, 31'inin özeti incelendi; 12'si seminerden "
            "aktarıldı. Tüm künyeler Crossref/OpenAlex/arXiv kayıtlarıyla doğrulandı (Bölüm 7).",
        ],
        [
            "Z-skor, kayan pencere (W = 30) ve parçalı-doğrusal RUL (125) içeren ön işleme hattının FD001–FD004 üzerinde "
            "uçtan uca çalışması",
            "Tamamlandı",
            "Hat dört alt veri setinde çalışıyor ve birim testlerle doğrulandı. FD002/FD004 için koşula göre normalizasyon "
            "eklendi (Bölüm 6).",
        ],
        [
            "Git deposu ve konfigürasyon yönetim altyapısının hazır olması",
            "Tamamlandı",
            "Özel GitHub deposu; kilitli bağımlılıklar (Python 3.12); YAML konfigürasyon; her değişiklikte otomatik test "
            "(ruff + pytest).",
        ],
    ],
    widths=[6.0, 2.3, 7.7],
    status_col=1,
)
para("", bold_prefix="Yapılan çalışmalar")
bullets(
    [
        (
            "Literatür: ",
            "Seminer ve öneri kaynakçası birleştirildi ve 25 yeni kaynakla genişletildi. Tam metni incelenen "
            "C-MAPSS çalışmalarının ön işleme protokolleri (normalizasyon, pencere uzunluğu, RUL tavanı, "
            "validation yöntemi) ve raporlanan sonuçları tabloya işlendi.",
        ),
        (
            "Literatürden çıkan temel bulgu: ",
            "Tam metni incelenen dokuz çalışma üç farklı normalizasyon (min-max [−1, 1], "
            "min-max [0, 1], Z-skor), sabit veya alt veri setine bağlı pencere (ör. 30/20/30/15), 125 veya 130 RUL tavanı ve "
            "farklı validation yöntemleri kullanmaktadır; bir çalışma test hedefini de kırpmaktadır. Ramasso ve Saxena (2014) "
            "70'ten fazla C-MAPSS yayınında sonuçların karşılaştırılmasının güç olduğunu raporlamıştır. Bu durum tezin çıkış "
            "noktasını doğrudan desteklemektedir.",
        ),
        (
            "Altyapı: ",
            "Proje iskeleti, bağımlılık yönetimi, birim testler ve sürekli entegrasyon kuruldu. Veri seti NASA'nın "
            "güncel adresinden indirilip 12 dosyanın SHA-256 özetleri kayıt altına alındı.",
        ),
        (
            "Tez yazımı: ",
            "Giriş ve Kaynak Araştırması bölümleri Selçuk FBE şablonunda ve yazım kılavuzundaki atıf "
            'biçimiyle ("ve ark.", yazar-yıl) yazıldı.',
        ),
    ]
)
table(
    ["Öneride tanımlanan çıktı", "Dosya / konum"],
    [
        ["(1) Sistematik literatür özet tablosu", "IP1_Literatur_Ozet_Tablosu.xlsx"],
        ["(2) Standart deney protokolü dokümanı", "docs/decisions.md (depo); tez taslağı Bölüm 3"],
        ["(3) Çalışır ön işleme hattı kodu", "src/rulbench/data.py, splits.py; tests/test_data.py"],
        [
            "(4) Giriş ve Literatür Taraması taslağı",
            "MuammerMahirUslu_248273001013_Tez_Taslak.docx – Bölüm 1 ve 2",
        ],
    ],
    widths=[6.5, 9.5],
)

# ------------------------------------------------------------------ WP-2
h("3. İP-2 – Veri Anlama, Keşifsel Analiz ve Değerlendirme Çerçevesi", size=12.5, before=12)
para(
    "FD001–FD004'ün istatistiksel ve görsel analizi; çalışma koşulları ve arıza modlarına göre veri yapısının "
    "karakterize edilmesi; değerlendirme çerçevesinin yazılması; veri bölme protokolünün sabitlenmesi.",
    bold_prefix="Hedef: ",
)
table(
    ["Öneride tanımlanan başarı ölçütü", "Durum", "Kanıt / açıklama"],
    [
        [
            "FD001–FD004 için sensör korelasyonları, RUL dağılımları ve çalışma koşulu kümelemelerinin raporlanması",
            "Tamamlandı",
            "8 şekil ve sayısal özet (results/eda/); tez taslağı Bölüm 3.1–3.2.",
        ],
        [
            "Tüm metrikleri tek bir API ile hesaplayan, birim testli değerlendirme modülü",
            "Tamamlandı",
            "RMSE, MAE, R², PHM08 Skor (toplam ve motor başı ortalama); scikit-learn ve elle hesaplanan değerlerle test "
            "edildi.",
        ],
        [
            "Veri bölümleme tohumlarının sabitlenip yeniden üretilebilir kılınması",
            "Tamamlandı",
            "Motor bazlı %20 validation, tohum 0; bölmeler dosyada saklı ve tüm mimarilerce ortak.",
        ],
    ],
    widths=[6.0, 2.3, 7.7],
    status_col=1,
)
para("", bold_prefix="Keşifsel analizin temel bulguları")
bullets(
    [
        (
            "Kısa test motorları: ",
            "FD002'de 6, FD004'te 11 test motoru 30 çevrimden kısadır (W = 50'de 24 ve 20). Bu "
            "motorların penceresi ilk satır tekrarlanarak tamamlanmakta, sayıları her sonuçla "
            "raporlanmaktadır.",
        ),
        (
            "Sensör seçimi: ",
            "Önerideki 14 sensörlük liste dört alt veri setinde de geçerlidir. FD002/FD004'te küresel ölçekte "
            "hiçbir sensör sabit değildir; ancak her çalışma koşulunun içinde aynı 7 sensör sabittir.",
        ),
        (
            "Çalışma koşulları: ",
            "FD002/FD004'te operasyonel ayarlar 6 noktada toplanır. Örnek bir sensörün çevrimle "
            "korelasyonu küresel Z-skorda 0,00, koşula göre normalizasyonda 0,70'tir.",
        ),
        (
            "Arıza modları: ",
            "İki arıza modlu FD003/FD004'te s7, s12, s15, s20 ve s21 motorların yaklaşık yarısında bir "
            "yönde, yarısında ters yönde değişir (FD001'de tüm motorlarda aynı yön). Bu nedenle RUL ile "
            "ortalama korelasyonları sıfıra yaklaşır.",
        ),
        (
            "Test hedefi: ",
            "FD002 ve FD004 test motorlarının %22–27'sinin gerçek RUL'u 125'in üzerindedir; test hedefini "
            "kırpan ve kırpmayan çalışmalar doğrudan karşılaştırılamaz.",
        ),
    ]
)
table(
    ["Öneride tanımlanan çıktı", "Dosya / konum"],
    [
        [
            "(1) EDA raporu ve görselleri",
            "results/figures/eda/, results/eda/summary.json; tez taslağı Bölüm 3.2",
        ],
        [
            "(2) Değerlendirme metrik modülü ve birim testleri",
            "src/rulbench/metrics.py, tests/test_metrics.py",
        ],
        ["(3) Sabit veri bölümleme konfigürasyonları", "configs/splits/, configs/data.yaml"],
        ["(4) Veri ve Yöntem bölümü taslağı", "Tez taslağı Bölüm 3"],
    ],
    widths=[6.5, 9.5],
)

# ------------------------------------------------------------------ WP-3
h("4. İP-3 – Mimarilerin Uyarlanması ve Baseline Eğitimler", size=12.5, before=12)
para(
    "Yedi mimarinin (CNN, LSTM, Bi-LSTM, GRU, TCN, CNN-LSTM, Transformer) RUL tahmini için uyarlanması, ortak "
    "arayüzlü modüler bir model kütüphanesinin oluşturulması ve varsayılan hiperparametrelerle baseline eğitimlerin "
    "koşulması.",
    bold_prefix="Hedef: ",
)
lstm1 = g14[(g14.model == "lstm") & (g14.subset == "FD001")].test_rmse.iloc[0]
cnn1 = g14[(g14.model == "cnn") & (g14.subset == "FD001")].test_rmse.iloc[0]
table(
    ["Öneride tanımlanan başarı ölçütü", "Durum", "Kanıt / açıklama"],
    [
        [
            "Yedi mimarinin ortak eğitim/değerlendirme arayüzü altında çalıştırılabilmesi",
            "Tamamlandı",
            "Tek bir model arayüzü ve ortak regresyon başlığı; 74 birim testi geçiyor.",
        ],
        [
            "Her mimari × 4 alt veri seti için en az bir baseline modelin eğitilip RMSE ve Skor'un raporlanması",
            "Tamamlandı",
            "28 eğitim iki kez koşuldu (17 ve 14 öznitelik). RMSE, MAE, R², Skor, parametre sayısı, eğitim süresi ve CPU "
            "gecikmesi kaydedildi.",
        ],
        [
            "Baseline sonuçların literatürdeki referanslarla aynı büyüklük mertebesinde olması",
            "Tamamlandı",
            f"FD001'de LSTM {tr(lstm1)} (Zheng ve ark. 2017: 16,14), CNN {tr(cnn1)} (Sateesh Babu ve ark. 2016: 18,45). CNN "
            "ve TCN varsayılan ayarlarla aşırı uyum gösteriyor.",
        ],
    ],
    widths=[6.0, 2.3, 7.7],
    status_col=1,
)

para(
    "Varsayılan hiperparametrelerle test RMSE değerleri (resmi, kırpılmamış hedef; 14 öznitelik; tohum 0). Bu "
    "tablo bir mimari sıralaması değildir: varsayılan ayarlar her mimari için eşit derecede uygun olmadığından adil "
    "karşılaştırmayı İP-4'teki eşit bütçeli HPO sağlayacaktır.",
    italic=True,
    size=10,
)
r14, sc14 = piv(g14, "test_rmse"), piv(g14, "test_score")
params = g14.groupby("model")["params"].first()
lat = g14.groupby("model")["latency_ms_cpu_b1"].mean()
table(
    ["Mimari", "Parametre", "FD001", "FD002", "FD003", "FD004", "CPU gecikmesi (ms)"],
    [
        [NAMES[m], tr(params[m], 0), *[tr(r14.loc[m, s]) for s in SUBSETS], tr(lat[m])]
        for m in ORDER
    ],
    widths=[2.6, 2.2, 1.8, 1.8, 1.8, 1.8, 3.0],
)

d17 = piv(g14, "test_rmse") - piv(g17, "test_rmse")
improved = int((d17 < 0).sum().sum())
para("", bold_prefix="Önemli bulgular")
bullets(
    [
        (
            "Ön işlemenin etkisi: ",
            "FD004'te yalnızca koşula göre normalizasyon, LSTM'in test RMSE'sini 30,28'den 26,78'e "
            "(−3,5), Skor'unu 8.601'den 4.685'e (−%46) düşürmektedir. Bu fark, literatürde mimariler "
            "arasında raporlanan farklarla aynı büyüklüktedir.",
        ),
        (
            "Değerlendirme konvansiyonu: ",
            "Aynı tahminlerde test hedefi 125'te kırpıldığında FD002/FD004 RMSE'si 11–13 çevrim "
            "düşmektedir. Bu yüzden ana sonuçlar resmi (kırpılmamış) hedefle raporlanmakta, "
            "kırpılmış değerler yalnızca literatür karşılaştırması için tutulmaktadır.",
        ),
        (
            "Operasyonel ayarlar (17 → 14 öznitelik): ",
            f"Ayarlar girdiden çıkarıldığında 28 karşılaştırmanın {loc(improved)} "
            "test hatası düşmüştür. Etki tek koşullu alt veri setlerinde belirgindir: ortalama değişim FD001'de "
            f"{tr(d17['FD001'].mean())}, FD003'te {tr(d17['FD003'].mean())} RMSE (FD003'te yedi mimarinin yedisinde iyileşme). "
            f"Çok koşullu FD002/FD004'te ortalama etki küçüktür ({tr(d17['FD002'].mean())} ve {tr(d17['FD004'].mean())}).",
        ),
        (
            "Aşırı uyum: ",
            "Varsayılan ayarlarla CNN (FD001'de eğitim RMSE'si 5,8, validation 20,7) ve TCN aşırı uyum "
            "göstermektedir. Diğer mimarilerden fazla ayar almamaları için elle ayarlanmamışlardır; bunu HPO "
            "çözecektir.",
        ),
        (
            "Çıkarım gecikmesi (H3): ",
            f"CPU'da tek örnekli çıkarımda CNN ({tr(lat['cnn'])} ms) ve Transformer "
            f"({tr(lat['transformer'])} ms), LSTM/GRU'dan ({tr(lat['lstm'])} ms) hızlıdır. H3 CNN için ön destek bulmaktadır, "
            "TCN için daha zayıftır.",
        ),
    ]
)
table(
    ["Öneride tanımlanan çıktı", "Dosya / konum"],
    [
        [
            "(1) Modüler model kütüphanesi (PyTorch)",
            "src/rulbench/models/, train.py; tests/test_models.py",
        ],
        [
            "(2) Baseline eğitim logları ve checkpoint'ler",
            "results/baseline*/runs/*.json (epoch eğrileri ve motor bazlı test "
            "tahminleri dahil); checkpoints/; MLflow kayıtları",
        ],
        [
            "(3) Mimari × alt veri seti baseline sonuç tablosu",
            "results/baseline_14feat/grid.csv (17 öznitelikli: results/baseline/grid.csv)",
        ],
        ["(4) Yöntem bölümünde mimari açıklamaları", "Tez taslağı Bölüm 3.6 ve Çizelge 3.3"],
    ],
    widths=[6.5, 9.5],
)

# ------------------------------------------------------------------ WP-4
h("5. İP-4 – Hiperparametre Optimizasyonu ve Nihai Eğitimler", size=12.5, before=12)
para(
    "Her mimari × alt veri seti için eşit bütçeli Bayesyen (TPE) hiperparametre optimizasyonu; en iyi "
    "yapılandırmalarla çoklu tohum altında nihai eğitimler; ortalama ve standart sapma temelli sonuçların elde "
    "edilmesi.",
    bold_prefix="Hedef: ",
)
if not WP4_CLOSED:
    para(
        "İP-4 sürmektedir. Hiperparametre araması ve nihai eğitimlerin ilk turu tamamlanmış olup bu bölümdeki "
        "sonuçlar ön sonuçtur; İP-4 süresince kalan işler aşağıda listelenmiştir.",
        bold_prefix="Durum: ",
    )
    para("", bold_prefix="İP-4'te kalan işler")
    bullets(WP4_REMAINING)
table(
    ["Öneride tanımlanan başarı ölçütü", "Durum", "Kanıt / açıklama"],
    [
        [
            "Mimari başına 50 deneme × 7 mimari × 4 alt veri seti = 1.400 HPO denemesinin tamamlanması",
            ("Tamamlandı" if WP4_CLOSED else "Tamamlandı (ilk tur)") if hpo_done else "Kısmen",
            f"{tr(hpo_trials, 0)} deneme tamamlandı ({len(best_cfg)}/28 çalışma). Kesintiye uğrayan denemeler bütçeye "
            "sayılmadı.",
        ],
        [
            "Her mimari × alt veri seti için en az 3 tohumla nihai eğitimler (≥ 84 çalışma)",
            (
                ("Tamamlandı" if WP4_CLOSED else "Tamamlandı (ilk tur)")
                if n_final >= 84
                else ("Kısmen" if n_final else "Bekliyor")
            ),
            f"{n_final} nihai eğitim (ana protokol). Her biri eğitim motorlarıyla, sabit validation setinde erken "
            "durdurmayla eğitilip test setinde bir kez değerlendirildi. Önerideki yeniden eğitim protokolüyle de 84 "
            "eğitim yapıldı (ablasyon A6).",
        ],
        [
            "Tüm sonuçların merkezi bir deney izleme sisteminde kayıt altına alınması",
            "Tamamlandı" if WP4_DONE else "Kısmen",
            "HPO denemeleri Optuna veritabanında (çalışma başına bir SQLite dosyası) ve CSV olarak; nihai "
            "eğitimler MLflow'da ve JSON kayıtlarında (motor bazlı test tahminleri dahil).",
        ],
    ],
    widths=[6.0, 2.3, 7.7],
    status_col=1,
)
para("", bold_prefix="Optimizasyon protokolü")
bullets(
    [
        (
            "Örnekleyici ve bütçe: ",
            "Optuna TPE (tohum 0), her mimari × alt veri seti için 50 deneme. Medyan "
            "budayıcı ilk 5 denemeden sonra devreye girer ve 10. epoch'tan itibaren medyanın gerisinde kalan denemeleri "
            "keser; bütçe (deneme sayısı) değişmez, yalnızca süre kısalır.",
        ),
        (
            "Amaç fonksiyonu: ",
            "Sabit motor bazlı validation setinde en iyi RMSE; en fazla 100 epoch, 15 epoch "
            "sabırla erken durdurma. Test verisi HPO sırasında hiç kullanılmadı.",
        ),
        (
            "Ortak arama uzayı: ",
            "öğrenme oranı log-üniform [10⁻⁵, 10⁻²], yığın boyutu {32, 64, 128, 256}, dropout "
            "[0, 0,5], L2 log-üniform [10⁻⁶, 10⁻²].",
        ),
        (
            "Mimariye özgü uzay: ",
            "CNN: kanal {32, 64, 128}, katman 1–4, çekirdek {3, 5, 7}. LSTM/Bi-LSTM/GRU: gizli "
            "birim {32, 64, 128}, katman 1–3. TCN: kanal {16, 32, 64}, seviye 3–5, çekirdek {2, 3, 5}. CNN-LSTM: kanal "
            "{16, 32, 64}, evrişim katmanı 1–3, çekirdek {3, 5}, LSTM birimi {32, 64, 128}, LSTM katmanı 1–2. "
            "Transformer: d_model {32, 64, 128}, başlık {2, 4, 8}, katman 1–4, ileri besleme {64, 128, 256}.",
        ),
        (
            "Nihai eğitim: ",
            "En iyi yapılandırma 3 tohumla (0, 1, 2), HPO ile aynı düzende eğitildi: eğitim motorları, sabit "
            'validation setinde erken durdurma (en fazla 100 epoch, sabır 15). Öneride yazan "eğitim ve validation '
            'birleşiminde yeniden eğitim" protokolü de uygulandı; ancak bu protokolün bazı mimarileri haksız biçimde '
            "cezalandırdığı görüldüğünden ana sonuç olarak erken durdurmalı eğitim seçildi (aşağıda A6).",
        ),
    ]
)
if hpo_sum is not None and len(hpo_sum):
    bv = hpo_sum.pivot(index="model", columns="subset", values="best_val_rmse").reindex(ORDER)
    para("En iyi validation RMSE (HPO sonucu):", italic=True, size=10)
    table(
        ["Mimari", *SUBSETS],
        [
            [
                NAMES[m],
                *[
                    (tr(bv.loc[m, s_]) if s_ in bv.columns and pd.notna(bv.loc[m, s_]) else "–")
                    for s_ in SUBSETS
                ],
            ]
            for m in ORDER
        ],
        widths=[3.2, 3.2, 3.2, 3.2, 3.2],
    )
    prun = hpo_sum.pruned.sum() / max(1, hpo_sum[["complete", "pruned", "fail"]].sum().sum())
    para(
        f"Denemelerin %{poss(round(100 * prun))} budayıcı tarafından erken kesildi. Toplam HPO hesaplama "
        f"süresi yaklaşık {tr(hpo_sum.hpo_hours.sum(), 1)} saattir (Apple M4; 2–3 GPU ve 1 CPU işçisi paralel)."
    )
if fin is not None and n_final:
    mean = fin.pivot_table(
        index="model", columns="subset", values="test_rmse", aggfunc="mean"
    ).reindex(ORDER)
    std = fin.pivot_table(
        index="model", columns="subset", values="test_rmse", aggfunc="std"
    ).reindex(ORDER)
    para(
        "Nihai test RMSE (resmi, kırpılmamış hedef; 3 tohum ortalaması ± standart sapma, 14 öznitelik):",
        italic=True,
        size=10,
    )
    table(
        ["Mimari", *SUBSETS],
        [
            [
                NAMES[m],
                *[
                    (
                        f"{tr(mean.loc[m, s_])} ± {tr(std.loc[m, s_])}"
                        if s_ in mean.columns and pd.notna(mean.loc[m, s_])
                        else "–"
                    )
                    for s_ in SUBSETS
                ],
            ]
            for m in ORDER
        ],
        widths=[3.0, 3.25, 3.25, 3.25, 3.25],
    )
    sc = fin.pivot_table(
        index="model", columns="subset", values="test_score", aggfunc="mean"
    ).reindex(ORDER)
    cl = fin.pivot_table(
        index="model", columns="subset", values="test_clipped_rmse", aggfunc="mean"
    ).reindex(ORDER)
    para(
        "PHM08 Skor (resmi hedef, 3 tohum ortalaması) ve 125'te kırpılmış hedefle RMSE (literatür karşılaştırması "
        "için):",
        italic=True,
        size=10,
    )
    table(
        ["Mimari", *[f"Skor {x}" for x in SUBSETS], *[f"Kırp. {x}" for x in SUBSETS]],
        [
            [
                NAMES[m],
                *[
                    (tr(sc.loc[m, s_], 0) if s_ in sc.columns and pd.notna(sc.loc[m, s_]) else "–")
                    for s_ in SUBSETS
                ],
                *[
                    (tr(cl.loc[m, s_]) if s_ in cl.columns and pd.notna(cl.loc[m, s_]) else "–")
                    for s_ in SUBSETS
                ],
            ]
            for m in ORDER
        ],
        size=8,
    )
    base = piv(g14, "test_rmse")
    findings = []
    for s_ in SUBSETS:
        if s_ in mean.columns and mean[s_].notna().all():
            col = mean[s_].sort_values()
            m1, m2 = col.index[0], col.index[1]
            findings.append(
                f"{s_}: en düşük ortalama RMSE {NAMES[m1]} ({tr(col.iloc[0])} ± {tr(std.loc[m1, s_])}), "
                f"ikinci {NAMES[m2]} ({tr(col.iloc[1])} ± {tr(std.loc[m2, s_])})."
            )
    if findings:
        para("", bold_prefix="Bulgular")
        bullets(findings)
    if mean.notna().all().all():
        gain = base - mean
        hv = hpo_sum.pivot(index="model", columns="subset", values="best_val_rmse").reindex(ORDER)[
            SUBSETS
        ]
        bval = piv(g14, "best_val_rmse")
        n_val_better = int(((bval - hv) > 0).sum().sum())
        n_test_better = int((gain > 0).sum().sum())
        para(
            f"HPO, varsayılan ayarlara göre validation hatasını 28 durumun {loc(n_val_better)} düşürdü (ortalama "
            f"{tr((bval - hv).values.mean())} RMSE azalma). Test hatası ise 28 durumun {loc(n_test_better)} "
            f"iyileşti ve ortalamada {tr(abs(gain.values.mean()))} çevrim "
            f"{'azaldı' if gain.values.mean() > 0 else 'arttı'}. Etki mimariye göre çok farklıdır: test hatası en "
            f"çok {NAMES[gain.mean(axis=1).idxmax()]} mimarisinde azaldı (ortalama "
            f"{tr(gain.mean(axis=1).max())} çevrim)"
            + (
                f"; {NAMES[gain.mean(axis=1).idxmin()]} mimarisinde ise ortalama {tr(-gain.mean(axis=1).min())} "
                "çevrim arttı. "
                if gain.mean(axis=1).min() < 0
                else ". "
            )
            + "Varsayılan ayarlarla "
            "aşırı uyum gösteren evrişim tabanlı mimariler HPO'dan en çok yararlanırken, varsayılan ayarları zaten "
            "iyi olan mimarilerde validation kazancının teste yalnızca kısmen taşındığı görülmektedir. Bunun bir "
            "nedeni, 50 deneme arasından en düşük validation hatasının seçilmesinin bu değeri iyimser kılmasıdır "
            "(küçük validation setlerinde, örneğin FD001'deki 20 motorda, belirgin). Sıralamaların istatistiksel "
            "olarak anlamlı olup olmadığı İP-5'te test motoru bazlı eşleştirilmiş testlerle sınanacaktır; yukarıdaki "
            "sıralama tek başına bir üstünlük iddiası değildir."
        )
    if rt is not None and len(rt) >= 84:
        rm = rt.pivot_table(
            index="model", columns="subset", values="test_rmse", aggfunc="mean"
        ).reindex(ORDER)
        diff = rm - mean
        para("", bold_prefix="Nihai eğitim protokolü karşılaştırması (ablasyon A6)")
        para(
            "Tez önerisinde nihai modelin eğitim ve validation setlerinin birleşimi üzerinde yeniden eğitilmesi "
            "öngörülmüştü. Bu protokolde validation seti kalmadığı için erken durdurma yapılamaz; model, HPO'da en "
            "iyi validation hatasının görüldüğü epoch sayısı kadar sabit eğitilir. Her iki protokol de aynı en iyi "
            "yapılandırmalar ve aynı 3 tohumla uygulandı (test RMSE, 3 tohum ortalaması):"
        )
        table(
            ["Mimari", *[f"{x} ES" for x in SUBSETS], *[f"{x} Yeniden" for x in SUBSETS]],
            [
                [
                    NAMES[m],
                    *[tr(mean.loc[m, x]) for x in SUBSETS],
                    *[tr(rm.loc[m, x]) for x in SUBSETS],
                ]
                for m in ORDER
            ],
            size=8,
        )
        para(
            f"Erken durdurmalı eğitim (ES) 28 durumun {loc(int((diff > 0).sum().sum()))} daha düşük test hatası "
            f"vermiştir (ortalamada ES lehine {tr(diff.values.mean())} RMSE; en büyük fark "
            f"{NAMES[diff.stack().idxmax()[0]]} / {diff.stack().idxmax()[1]}: {tr(diff.values.max())}). Sabit epoch "
            "sayısıyla yeniden eğitim, özellikle en iyi epoch sayısı küçük olan ve tohumlar arasında erken durdurma "
            "noktası değişen yapılandırmalarda kırılgandır. Bu nedenle ana sonuç olarak HPO ile aynı eğitim düzenini "
            "kullanan erken durdurmalı protokol seçilmiş, önerideki protokol ablasyon olarak raporlanmıştır."
        )
    fig_dir = Path("results/figures/wp4")
    for fname, cap in (
        ("sekil_nihai_test_rmse.png", "Nihai test RMSE (3 tohum ortalaması ± std)."),
        ("sekil_hpo_yakinsama.png", "HPO yakınsaması: denemeler boyunca en iyi validation RMSE."),
        ("sekil_dogruluk_maliyet.png", "Doğruluk–çıkarım gecikmesi ilişkisi."),
    ):
        if (fig_dir / fname).exists():
            d.add_picture(str(fig_dir / fname), width=Cm(16))
            d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            para(cap, italic=True, size=9)
else:
    para(
        "İP-4 sürmektedir. Yukarıdaki sayılar rapor üretildiği andaki ilerlemeyi göstermektedir; nihai sonuçlar "
        "çalışma tamamlandığında bu bölüme eklenecektir.",
        italic=True,
    )
table(
    ["Öneride tanımlanan çıktı", "Dosya / konum"],
    [
        [
            "(1) HPO arama logları ve en iyi konfigürasyon dosyaları",
            "results/hpo/trials/*.csv, results/hpo/best/*.json, "
            "results/hpo/summary.csv; Optuna veritabanları results/hpo/db/",
        ],
        ["(2) Nihai eğitim checkpoint'leri", "checkpoints/final/*.pt"],
        [
            "(3) Mimari × alt veri seti × tohum sonuç matrisi",
            "results/final/grid.csv, summary.csv, matrix_*.csv",
        ],
        [
            "(4) Deney izleme panosu / rapor çıktıları",
            'MLflow (deney "final"), results/figures/wp4/, bu rapor',
        ],
    ],
    widths=[6.5, 9.5],
)

# ------------------------------------------------------------------ decisions
h("6. Öneriden sapmalar ve verilen yöntem kararları", size=12.5, before=12)
para(
    "Aşağıdaki kararlar İP-1–İP-3 sırasında veriye dayanarak verilmiş ve uygulanmıştır. Öneri metninden ayrıldıkları "
    "veya önerinin açık bıraktığı noktaları tamamladıkları için danışmanın bilgisine ve onayına sunulmaktadır."
)
table(
    ["Konu", "Öneride", "Uygulamada", "Gerekçe"],
    [
        [
            "FD002/FD004 normalizasyonu",
            "Küresel Z-skor; koşula göre normalizasyon İP-5'te B planı",
            "Koşula göre Z-skor (KMeans, k = 6; istatistikler yalnızca eğitim motorlarından)",
            "FD004'te RMSE −3,5; sonradan eklenmesi tüm deneyleri tekrarlatırdı. Yedi mimariye aynı biçimde uygulanıyor.",
        ],
        [
            "Model girdisi",
            "14 sensör + 3 operasyonel ayar (17 öznitelik)",
            "Yalnızca 14 sensör",
            f"Tek koşullu setlerde ayarlar gürültü; 28 karşılaştırmanın {loc(improved)} hata düştü. Ayarlar yalnızca çalışma "
            "koşulunu bulmak için kullanılıyor.",
        ],
        [
            "İstatistiksel test",
            "3 tohum üzerinden eşleştirilmiş t-testi / Wilcoxon",
            "Test motoru bazlı eşleştirilmiş Wilcoxon (n = 100–259), Friedman + kritik fark diyagramı, Holm düzeltmesi; 3 "
            "tohum korunuyor",
            "3 çiftle Wilcoxon'un en küçük p değeri 0,25'tir; test hiçbir sonuçta anlamlılığa ulaşamaz.",
        ],
        [
            "Kısa test motorları",
            "Belirtilmemiş",
            "İlk satır tekrarlanarak soldan doldurma; W tüm setlerde 30",
            "FD002'de 6, FD004'te 11 motor 30 çevrimden kısa.",
        ],
        [
            "Test hedefi",
            "Belirtilmemiş",
            "Resmi (kırpılmamış) RUL ana sonuç; 125'te kırpılmış ikincil",
            "Kırpma FD002/FD004 RMSE'sini 11–13 çevrim düşürüyor.",
        ],
        [
            "Validation",
            "Belirtilmemiş",
            "Motor bazlı %20, sabit tohum",
            "Pencere bazlı rastgele bölme aynı motoru iki sete düşürür.",
        ],
        [
            "Nihai eğitim protokolü",
            "En iyi yapılandırma eğitim + validation birleşiminde yeniden eğitilir",
            "Eğitim motorlarında, sabit validation setinde erken durdurmalı eğitim (3 tohum); önerideki protokol "
            "ablasyon A6 olarak raporlanıyor",
            "Sabit epoch'lu yeniden eğitim bazı mimarileri haksız biçimde cezalandırdı (Bölüm 5, A6).",
        ],
    ],
    widths=[3.0, 3.6, 4.6, 4.8],
    size=9,
)

# ------------------------------------------------------------------ references
h("7. Kaynakça doğrulaması", size=12.5, before=12)
para(
    "Seminer ve önerideki tüm künyeler Crossref, OpenAlex ve arXiv kayıtlarıyla tek tek kontrol edilmiştir. Tez "
    "taslağında yalnızca doğrulanan kaynaklara atıf yapılmıştır."
)
bullets(
    [
        (
            "He ve ark. (2023): ",
            'Öneri ve seminerdeki künye ("…rolling bearing using ARMA-DSGCN", RESS 234, 109208) '
            "hatalıdır; bu başlıkla bir makale yoktur ve DOI başka bir makaleye çıkmaktadır. Kastedilen çalışma He, Su, Zio ve "
            "ark. (2023), RESS 237, 109333'tür (ARMAGCN-GRU). Tez taslağına doğru künyeyle eklenmiştir. Hatalı künye onaylanmış "
            "önerinin kaynakçasında da yer almaktadır.",
        ),
        (
            "Düzeltilen diğer künyeler: ",
            "Lin ve Li (2022) (doğrusu IEEE TII 18(10)), Chadha ve ark. (2022) (doğrusu IEEE "
            "Access 10), Liao ve ark. (yıl 2016), Zhang, J. ve ark. (DOI). Öztürk (2024) seminer metninde atıf alıp "
            "kaynakçada eksik kalmıştı; eklendi.",
        ),
        (
            "Bulunamayanlar: ",
            "Wu ve ark. (2021), Zhu ve ark. (2023), Zhu, Y. ve ark. (2022), Meli ve Pasquarelli (2023), "
            "Shukla (2020), Kim (2025). Bu kaynaklar ve onlara dayanan sonuçlar tezde kullanılmamaktadır.",
        ),
        (
            "Atıf biçimi: ",
            "Öneride APA 7 kullanılmıştı; tez taslağı Selçuk FBE yazım kılavuzundaki biçime göre yazılmıştır.",
        ),
    ]
)

# ------------------------------------------------------------------ schedule
h("8. Takvim durumu", size=12.5, before=12)
para(
    "Öneri takvimine göre İP-4, 5.–8. aylarda (Ekim 2026 – Ocak 2027) yürütülmektedir. İP-1–İP-3 Ekim–Kasım "
    "aylarında kapandığı için İP-4 Kasım'da başlamıştır. "
    + (
        "Hiperparametre araması ve nihai eğitimlerin ilk turu, paralel çalıştırma sayesinde Kasım ortasında "
        "tamamlanmıştır. Kalan işlerle (Bölüm 5) birlikte İP-4'ün planlanan dönem içinde, Ocak 2027 sonuna kadar "
        "kapanması ve önceki iş paketlerindeki gecikmenin bu süre içinde telafi edilmesi öngörülmektedir."
        if WP4_DONE
        else "Hiperparametre araması paralel yürütülmekte olup 1.400 denemenin İP-4'e ayrılan süre içinde bitmesi "
        "beklenmektedir."
    )
)

# ------------------------------------------------------------------ advisor items + next steps
h("9. Danışman görüşü beklenen konular", size=12.5, before=12)
bullets(
    [
        "Bölüm 6'daki yöntem kararlarının (özellikle koşula göre normalizasyon, 14 öznitelik ve test motoru bazlı "
        "istatistiksel test) onaylanması.",
        "Onaylı tez önerisindeki hatalı He ve ark. (2023) künyesi için bir düzeltme işlemi gerekip gerekmediği.",
        'Nihai eğitim protokolü kararının onaylanması: önerideki "eğitim + validation ile yeniden eğitim" yerine '
        "erken durdurmalı eğitimin ana sonuç olarak kullanılması (Bölüm 5, ablasyon A6).",
    ]
)
h("10. Sonraki adımlar" + (" (İP-5)" if WP4_CLOSED else " (İP-4 / İP-5)"), size=12.5, before=12)
bullets(
    ([] if WP4_DONE else ["HPO'nun ve 84 nihai eğitimin tamamlanması."])
    + ([] if WP4_CLOSED else [f"İP-4: {x[0].lower() + x[1:]}" for x in WP4_REMAINING])
    + [
        "Test motoru bazlı eşleştirilmiş Wilcoxon testleri, Friedman testi, kritik fark diyagramları ve Holm "
        "düzeltmesi; etki büyüklükleri ve güven aralıkları.",
        "Doğruluk–hesaplama maliyeti Pareto analizi.",
        "Ablasyonlar: koşula göre normalizasyon (A1) ve 17/14 öznitelik (A5) en iyi yapılandırmalarla; pencere "
        "uzunluğu (A3) ve RUL_early (A4) duyarlılık analizleri.",
        "Tez taslağı Bölüm 4'ün nihai sonuçlarla yeniden yazılması.",
    ]
)

d.core_properties.title = "İP-1–İP-4 İlerleme Raporu"
d.core_properties.author = "Muammer Mahir USLU"
d.save(OUT)
print(OUT)
