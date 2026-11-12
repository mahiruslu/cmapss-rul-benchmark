"""Combined WP-1..WP-3 progress report for the advisor (Turkish, .docx).

Usage: uv run --with python-docx python tools/build_ip_report.py [output.docx]
Numbers come from results/ (baseline grids) so the report stays in sync with the experiments.
"""

import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

TEZ = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/Docs/YL/TEZ"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else TEZ / "IP1-3_Ilerleme_Raporu.docx"
FONT = "Times New Roman"
DATE = "12.11.2026"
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


def tr(x, nd=2):
    s = f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "−")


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
    ("İş Paketleri İP-1, İP-2 ve İP-3", 12),
):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(line)
    r.bold, r.font.size, r.font.name = True, Pt(size), FONT
info = [
    ("Öğrenci", "Muammer Mahir USLU (248273001013)"),
    ("Danışman", "Doç. Dr. Ahmet Cevahir ÇINAR"),
    ("Tez başlığı", TITLE),
    ("Kapsanan iş paketleri", "İP-1 (1. ay), İP-2 (2. ay), İP-3 (3.–4. aylar)"),
    ("Öneriye göre planlanan dönem", "Haziran – Eylül 2026"),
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
            "Gecikmeli",
            "Ön kararlar verildi (Bölüm 5); HPO modülü sıradaki iş",
        ],
    ],
    widths=[4.5, 2.6, 2.2, 6.7],
    status_col=2,
)
para(
    "İP-1, İP-2 ve İP-3'ün öneride tanımlanan tüm çıktıları tamamlanmıştır. Ancak kodlama ve deney çalışmalarının "
    "büyük kısmı Eylül sonu–Kasım başında yapıldığından bu iş paketleri planlanandan geç kapanmıştır. Takvim "
    "durumu ve telafi planı Bölüm 7'de verilmiştir."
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
            "aktarıldı. Tüm künyeler Crossref/OpenAlex/arXiv kayıtlarıyla doğrulandı (Bölüm 6).",
        ],
        [
            "Z-skor, kayan pencere (W = 30) ve parçalı-doğrusal RUL (125) içeren ön işleme hattının FD001–FD004 üzerinde "
            "uçtan uca çalışması",
            "Tamamlandı",
            "Hat dört alt veri setinde çalışıyor ve birim testlerle doğrulandı. FD002/FD004 için koşula göre normalizasyon "
            "eklendi (Bölüm 5).",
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
            f"Ayarlar girdiden çıkarıldığında 28 karşılaştırmanın {improved}'sinde "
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

# ------------------------------------------------------------------ decisions
h("5. Öneriden sapmalar ve verilen yöntem kararları", size=12.5, before=12)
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
            f"Tek koşullu setlerde ayarlar gürültü; 28 karşılaştırmanın {improved}'sinde hata düştü. Ayarlar yalnızca çalışma "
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
    ],
    widths=[3.0, 3.6, 4.6, 4.8],
    size=9,
)

# ------------------------------------------------------------------ references
h("6. Kaynakça doğrulaması", size=12.5, before=12)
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
h("7. Takvim durumu", size=12.5, before=12)
para(
    "Öneri takvimine göre İP-3 Eylül sonunda tamamlanmalı ve İP-4 (5.–8. aylar, Ekim 2026 – Ocak 2027) Ekim'de "
    "başlamalıydı. İP-1–İP-3 çıktıları Ekim–Kasım aylarında tamamlanabildiği için İP-4 yaklaşık altı hafta gecikmeyle "
    "başlamaktadır. HPO'nun hesaplama yükü sınırlıdır: varsayılan yapılandırmalarla bir eğitim 10–80 saniye "
    "sürmektedir ve umut vaat etmeyen denemeler budayıcıyla erken kesilecektir. Bu nedenle 1.400 denemenin İP-4'e "
    "ayrılan süre içinde tamamlanması ve gecikmenin İP-4 sonunda kapatılması öngörülmektedir."
)

# ------------------------------------------------------------------ advisor items + next steps
h("8. Danışman görüşü beklenen konular", size=12.5, before=12)
bullets(
    [
        "Bölüm 5'teki yöntem kararlarının (özellikle koşula göre normalizasyon, 14 öznitelik ve test motoru bazlı "
        "istatistiksel test) onaylanması.",
        "Onaylı tez önerisindeki hatalı He ve ark. (2023) künyesi için bir düzeltme işlemi gerekip gerekmediği.",
        "İP-4 için GPU kaynağı (üniversite HPC veya bulut) imkânı.",
    ]
)
h("9. Sonraki adımlar (İP-4)", size=12.5, before=12)
bullets(
    [
        "Optuna TPE ve medyan budayıcı ile HPO modülü; mimariye özgü arama uzaylarının kesinleştirilmesi.",
        "7 × 4 × 50 = 1.400 HPO denemesi; en iyi yapılandırmalarla 3 tohumlu 84 nihai eğitim.",
        "Tez taslağı Bölüm 4'ün 14 öznitelikli sonuçlarla güncellenmesi; 17/14 öznitelik karşılaştırmasının ablasyon "
        "olarak eklenmesi.",
    ]
)

d.core_properties.title = "İP-1–İP-3 İlerleme Raporu"
d.core_properties.author = "Muammer Mahir USLU"
d.save(OUT)
print(OUT)
