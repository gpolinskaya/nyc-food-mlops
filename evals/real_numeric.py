"""
Проверка числовых утверждений и методологических объяснений в тексте ответа агента.

Версия методики оценки 1.1 (ревизия по пилотному запуску). Заменяет прежний критерий
numbers_in_text_verified. Тот сверял числа вида 4.7 только с рейтингом, B2, M3 и покрытием
рекомендованных заведений и поэтому:
- считал ошибкой верно округленные баланс тональности D6 и надежность групп (ложные провалы);
- не проверял многозначные числа (99.9, 77.9%), числа с 4 знаками (0.9996) и целые (1264 отзыва),
  то есть пропускал возможные ошибки (ложные зачеты).

Новая проверка устанавливает, к какому показателю относится каждое число:
1. Из текста убираются числа, которые не являются утверждениями о данных: цитаты из отзывов,
   названия и адреса заведений, идентификаторы, даты, время, коды групп и моделей, номера пунктов,
   почтовые индексы, места в рейтинге.
2. Для каждого оставшегося числа определяются заведение (по упоминанию в той же строке, абзаце,
   столбце таблицы или в поле reason), характеристика (группа D6) и показатель (рейтинг Google,
   сглаженный B2, M3, покрытие, процентиль, баланс, надежность, отзывы, упоминания).
3. Число сверяется с результатами инструментов этого запуска с учетом вложенности, только для
   найденного заведения, характеристики и показателя, с допуском на округление до указанного
   числа знаков. Проценты сравниваются с долей * 100. Точка и запятая равноправны.

Методика 1.2 (ревизия по полному запуску V2.5, сценарии R04-R38):
- разделители тысяч: пробел, неразрывный и узкий пробел ("9 998", "12 290") - R06, R07, R23;
- единица после числа с любым падежным окончанием прилагательного ("346 историческим отзывам") - R04;
- пороги в виде знаков (">= 5", "≥ 5", "36 < 50") - R21, R33; оборот "5.0 при 18 отзывах" - рейтинг (R16);
- шкала "4.87 из 5": 5 - граница шкалы, а не утверждение (R38); "4 из 5 упоминаний" - приближенная доля;
- идентификатор CAMIS и дата инспекции (в т. ч. "16.09.2026") сверяются со строковыми полями профиля
  того же заведения, а не просто исключаются (R27);
- производная доля ("остальные ≈10,4% — нейтральные") сверяется с 100 - доля позитива - доля негатива
  того же заведения и группы (R23);
- число файла ("5 заведений" при сохранении) сверяется с rows результата save_recommendations (R30);
- типографский апостроф в названии (Aguilar’s) и опечатка в названии: заведение пункта нумерованного
  списка определяется по позиции в списке venues ответа (R13, R17);
- размер референсной выборки сверяется с группой, к которой он относится (R23).
Число по-прежнему признается достоверным только при совпадении с показателем установленного
заведения и характеристики; присутствие числа где-либо в результатах инструментов не достаточно.

Итоги по числу:
- verified: совпадает с показателем установленного заведения и характеристики;
- contradicted: показатель установлен, но число не совпадает (неверное значение, ошибочное
  округление, значение другого заведения, подмена показателя, например рейтинга оценкой M3);
- fabricated: числа нет нигде в результатах инструментов, в запросе и в константах методики;
- expert: число встречается в результатах, но принадлежность установить надежно нельзя.
  Такие утверждения не засчитываются автоматически, а направляются эксперту.
"""

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- словари (собственные, не из промпта агента)

GROUP_PATTERNS = [
    ("G11", r"скорост\w*(?:\s+и\s+организац\w*)?(?:\s+обслуживан\w*)?|быстр\w*\s+(?:обслуж|подач)\w*|медленн\w*|ожидани\w*|speed|wait"),
    ("G05", r"приготовлен\w*|состояни\w*\s+блюд|температур\w*"),
    ("G04", r"\bед(?:а|ы|у|е|ой)\b|вкус\w*|\bfood\b|taste"),
    ("G08", r"персонал\w*|сервис\w*|обслуживани\w*|официант\w*|руководств\w*|\bstaff\b|\bservice\b"),
    ("G07", r"напит\w*|коктейл\w*|\bdrinks?\b"),
    ("G06", r"интерьер\w*|пространств\w*|комфорт\w*|interior|decor"),
    ("G02", r"атмосфер\w*|публик\w*|развлечен\w*|atmosphere"),
    ("G14", r"\bцен(?:а|ы|у|е|ой)\b|стоимост\w*|порци\w*|ценност\w*|\bprice\b|\bvalue\b"),
    ("G15", r"чистот\w*|гигиен\w*|\bclean\w*"),
    ("G01", r"ассортимент\w*|\bменю\b|\bmenu\b"),
    ("G03", r"доставк\w*|навынос|delivery|takeout"),
    ("G09", r"расположени\w*|режим\w*\s+работы|location"),
    ("G10", r"расчет\w*|расчёт\w*|сбор\w*|акци\w*|чаев\w*"),
    ("G12", r"стабильност\w*|аутентичност\w*|концепци\w*"),
    ("G13", r"удобств\w*|правил\w*|туалет\w*|парковк\w*"),
]

METRICS = {
    "score": {"score"},
    "coverage": {"coverage"},
    "percentile": {"percentile_global", "percentile_used"},
    "balance": {"balance_eb"},
    "reliability": {"reliability"},
    "mentions": {"mentions", "matching_reviews"},
    "reviews": {"num_of_reviews", "venue_reviews_total", "matching_reviews", "returned"},
    "adjusted": {"rating_adjusted"},
    "google": {"avg_rating"},
    "rating": {"avg_rating", "rating_adjusted"},
    "stars": {"rating"},
    "share": {"share_pos_eb", "share_neg_eb"},     # 1.2: доли позитивных и негативных упоминаний (R23)
    "weight": {"weight"},
    "candidates": {"total_candidates", "eligible_candidates", "excluded_candidates", "returned", "total_found",
                   "reference_size", "insufficient_coverage", "no_requested_records", "answer_venues", "rows"},
}
METRIC_PATTERNS = [   # порядок важен только при равной позиции
    ("adjusted", r"сглаж\w*(?:\s+(?:историческ\w*\s+)?(?:оценк\w*|рейтинг\w*))?|\bB2\b|smoothed|adjusted"),
    ("google", r"исходн\w*(?:\s+рейтинг\w*)?|рейтинг\w*\s+google|google\s+rating|исторический\s+рейтинг\w*(?:\s+google)?"),
    ("score", r"\bM3\b(?:\s+score)?|оценк\w*\s+M3|соответстви\w*(?:\s+предпочтени\w*)?|match"),
    ("coverage", r"покрыти\w*|coverage"),
    ("percentile", r"процентил\w*|percentile"),
    ("share", r"позитив\w*|положительн\w*|негатив\w*|отрицательн\w*|positive|negative"),
    ("balance", r"баланс\w*(?:\s+(?:EB|тональност\w*))?|тональност\w*|balance|\bEB\b"),
    ("weight", r"\bвес\w*|\bweights?\b"),     # 1.2: веса групп M3 из аргументов вызова (R08, R11)
    ("reliability", r"надёжн\w*|надежн\w*|reliability"),
    ("mentions", r"упоминан\w*|mentions?"),
    ("reviews", r"отзыв\w*|reviews?"),
    ("stars", r"★|звезд\w*|stars?"),
    ("candidates", r"кандидат\w*|заведени\w*|ресторан\w*|кофе\w*|бар\w*|пиццери\w*|среди"),
    ("rating", r"рейтинг\w*|rating"),
]
FRACTION_METRICS = {"percentile_global", "percentile_used", "coverage", "score", "normalized_weight", "reliability",
                    "share_pos_eb", "share_neg_eb"}
GROUP_SPECIFIC = {"percentile_global", "percentile_used", "balance_eb", "mentions", "matching_reviews", "reliability",
                  "reference_size", "share_pos_eb", "share_neg_eb", "weight"}
GROUP_LEVEL = {"reliability"}       # свойство группы, не заведения
VENUE_FREE = {"answer_venues", "total_candidates", "eligible_candidates", "excluded_candidates", "returned", "total_found",
              "reference_size", "insufficient_coverage", "no_requested_records", "rows", "weight"}
THRESHOLD_WORDS = (r"(?:(?<![а-яёa-z])(?:не\s+)?(?:менее|меньше|более|больше|ниже|выше|свыше|от|до|less\s+than|more\s+than|at\s+least|under|over)"
                   r"|[<>≤≥⩽⩾]=?|=<|>=|<=)\s*$")
# 1.2: разделитель тысяч - обычный, неразрывный или узкий пробел ("9 998"); группы по три цифры
THOUSANDS = "\u0020\u00a0\u202f\u2009"
NUMBER = re.compile(r"(?<![\w.,])([-+−]?\d{1,3}(?:[" + THOUSANDS + r"]\d{3})+(?![\d.,]\d)|[-+−]?\d+(?:[.,]\d+)?)(\s?%)?(?![\w])")
SCALE = re.compile(r"(?<=\d)\s+(?:из|/|out\s+of)\s+(?:5|10|100)\b(?![.,]\d)", re.IGNORECASE)
RATIO = re.compile(r"(?<![\w.,])(\d{1,2})\s+из\s+(\d{1,2})(?![\w.,])")
CAMIS = re.compile(r"\bCAMIS\b\W{0,4}(\d{5,10})", re.IGNORECASE)
DATE_DMY = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./]((?:19|20)\d{2})\b")
REMAINDER = re.compile(r"остальн\w*|прочи\w*|нейтральн\w*|neutral|the\s+rest", re.IGNORECASE)
MASK_PATTERNS = [
    r"«[^»\n]*»", r"\"[^\"\n]*\"", r"“[^”\n]*”", r"„[^“\n]*“",
    r"0x[0-9a-fA-F]+(?::0x[0-9a-fA-F]+)?", r"ranking_[0-9a-f]+", r"DEMO-\d+", r"[\w\-]+\.(?:csv|json)\b",
    r"\b\d{4}-\d{2}-\d{2}\b", r"\b\d{1,2}:\d{2}\b", r"\b(?:19|20)\d{2}\b", r"\bNY\s+\d{5}\b", r"\b\d{5}(?:-\d{4})?\b",
    r"\b[A-Z]\d{1,3}\b", r"топ-\d+", r"top-?\d+", r"\b\d{1,2}[./]\d{1,2}[./](?:19|20)\d{2}\b",
    r"\bCAMIS\b\W{0,4}\d{5,10}", r"\b\d+-(?:е|й|я|го|м|ое|ее)\s+мест\w*", r"\(\d+/\d+\)",
    r"(?m)^\s*\d+[.)]\s", r"\b\d+(?:st|nd|rd|th)\b",
    r"\(\s*\d+(?:[.,]\d+)?\s*[–\-]\s*\d+(?:[.,]\d+)?\s*\)",   # шкала "(0–1)"
    r"(?:шкал\w*\s+)?от\s+[-−+]?\d+(?:[.,]\d+)?\s+до\s+[-−+]?\d+(?:[.,]\d+)?(?=\s*[)\],;.]|$)",   # 1.2: "(шкала от −1 до +1)"
    r"\b\d+[A-Za-z]?\s+(?:[NSEW]\.?\s+)?[\w.]+(?:\s+[\w.]+)?\s+(?:St|Street|Ave|Avenue|Blvd|Rd|Road|Pl|Place|Way|Ln|Dr|Pkwy|Broadway)\b",
]


@dataclass
class Fact:
    value: float
    gid: str | None
    group: str | None
    key: str


@dataclass
class Claim:
    text: str
    value: float
    decimals: int
    percent: bool
    venues: list
    group: str | None
    metric: str | None
    threshold: bool
    context: str
    outcome: str = ""
    note: str = ""
    confidence: str | None = None
    group_confidence: str | None = None
    alternatives: list = field(default_factory=list)
    context_before: str = ""


# ---------------------------------------------------------------- факты из результатов инструментов

def collect_facts(calls):
    """Все числовые значения результатов инструментов с заведением, группой и именем показателя.
    Числа из текстов отзывов собираются отдельно: это не показатели, их пересказ проверяет эксперт."""
    facts, names, addresses = [], {}, {}
    review_numbers = set()

    def walk(obj, gid, group):
        if isinstance(obj, dict):
            gid = obj["gmap_id"] if isinstance(obj.get("gmap_id"), str) else gid
            group = obj["group_code"] if isinstance(obj.get("group_code"), str) else group
            if gid and isinstance(obj.get("name"), str):
                names[gid] = obj["name"]
            if gid and isinstance(obj.get("venue_name"), str):
                names.setdefault(gid, obj["venue_name"])
            if gid and isinstance(obj.get("address"), str):
                addresses[gid] = obj["address"]
            for key, value in obj.items():
                if isinstance(value, bool):
                    continue
                if key == "text" and isinstance(value, str):
                    review_numbers.update(float(x.replace(",", ".")) for x in re.findall(r"(?<![\w.,])\d+(?:[.,]\d+)?", value))
                if isinstance(value, (int, float)):
                    facts.append(Fact(float(value), gid, group, key))
                elif isinstance(value, (dict, list)):
                    walk(value, gid, key if re.fullmatch(r"G\d{2}", str(key)) else group)
        elif isinstance(obj, list):
            for item in obj:
                walk(item, gid, group)
    for call in calls:
        walk(call.get("result"), None, None)
    return facts, names, addresses, review_numbers


def known_constants():
    """Константы методики, которые агент вправе называть (пороги, параметры моделей)."""
    values = {50.0, 5.0, 0.5, 1.0, 2.0, 3.0, 10.2631, 10.26, 10.3}
    try:
        from src import ranking_config as rc
        values |= {float(rc.LOW_REVIEW_COUNT_THRESHOLD), float(rc.MIN_GROUP_MENTIONS), float(rc.MIN_COVERAGE),
                   float(rc.RATING_SMOOTHING_M)}
    except (ImportError, AttributeError, TypeError, ValueError):
        pass
    return values


# ---------------------------------------------------------------- разбор текста

def _norm(text):
    # 1.2: типографские апострофы и кавычки-апострофы приводятся к ' (Aguilar’s = Aguilar's)
    return re.sub(r"[‐-―−]", "-", text.lower()).replace("ё", "е").replace("’", "'").replace("ʼ", "'").replace("`", "'")


def venue_aliases(names):
    """Варианты написания названий для поиска упоминаний (полное, без уточнения после тире, первое слово)."""
    aliases = []
    first_words = {}
    for gid, name in names.items():
        n = _norm(name)
        forms = {n, n.split(" - ")[0].strip(), re.sub(r"\s*\(.*?\)", "", n).strip()}
        for form in forms:
            if len(form) >= 3:
                aliases.append((form, gid))
        word = re.split(r"[\s,\-]+", n)[0]
        if len(word) >= 4:
            first_words.setdefault(word, set()).add(gid)
    for word, gids in first_words.items():
        if len(gids) == 1:
            aliases.append((word, next(iter(gids))))
    return sorted(set(aliases), key=lambda a: -len(a[0]))


def mask_text(text, names, addresses):
    """Заменить пробелами то, что не является числовым утверждением (позиции символов сохраняются)."""
    chars = list(text)
    low = _norm(text)

    def blank(a, b):
        for i in range(a, b):
            if chars[i] != "\n":
                chars[i] = " "
    for pattern in MASK_PATTERNS:
        for m in re.finditer(pattern, text):
            blank(m.start(), m.end())
    for m in RATIO.finditer(text):          # 1.2: "4 из 5" проверяется отдельно как приближенная доля
        blank(m.start(), m.end())
    for m in SCALE.finditer(text):          # 1.2: "4.87 из 5" - граница шкалы не является утверждением
        blank(m.start(), m.end())
    pieces = set(names.values())
    for addr in addresses.values():
        pieces |= {p.strip() for p in addr.split(",") if re.search(r"\d", p) and len(p.strip()) >= 3}
    for piece in sorted(pieces, key=len, reverse=True):
        p = _norm(piece)
        if not p:
            continue
        start = low.find(p)
        while start != -1:
            blank(start, start + len(p))
            start = low.find(p, start + 1)
    return "".join(chars)


def _nearest(patterns, text, pos, line_start, window=70):
    """Ближайшее до позиции ключевое слово в той же строке: (метка, конец совпадения)."""
    best = None
    lo = max(line_start, pos - window)
    chunk = text[lo:pos]
    for label, pattern in patterns:
        for m in re.finditer(pattern, chunk, flags=re.IGNORECASE):
            cand = (m.end(), m.end() - m.start(), label)
            if best is None or cand[:2] > best[:2]:
                best = cand
    return best[2] if best else None


def _after(patterns, text, end):
    """Единица измерения сразу после числа: "118 исторических отзывов", "99.9-й процентиль", "4.5 ★"."""
    tail = re.split(r"[,;:()|\n]", text[end:end + 40])[0]
    # 1.2: все падежные окончания прилагательных ("историческим", "подходящими", "указанному")
    adjective = (r"(?:-[а-я]{1,3}\s+)?(?:[а-яё]+(?:ых|их|ой|ый|ий|ая|ое|ые|ого|его|ом|ем|ую|юю|им|ым|ими|ыми|ому|ему|ей|яя|ее)\s+)?")
    for label, pattern in patterns:
        if re.match(r"^\s*[-–—]?\s*" + adjective + r"(?:" + pattern + ")", tail, flags=re.IGNORECASE):
            return label
    return None


def _clause_context(line, start):
    """Текст текущей части предложения до числа и (с пониженной уверенностью) предыдущей части.
    Границы: запятая, точка с запятой, скобки. Двоеточие и тире границей не считаются ("M3: 0.99")."""
    seg = line[:start]
    cut = max(seg.rfind(","), seg.rfind(";"), seg.rfind("("), seg.rfind(")"))
    direct = seg[cut + 1:]
    prev = seg[:max(cut, 0)]
    pcut = max(prev.rfind(","), prev.rfind(";"), prev.rfind(")"))
    inherited = prev[pcut + 1:] if cut >= 0 else ""
    return direct, inherited[-80:]


def _parse(token):
    """Значения числа: запятая может быть десятичной или разделителем тысяч."""
    token = re.sub("[" + THOUSANDS + "]", "", token)       # 1.2: "9 998" -> 9998
    token = token.replace("−", "-").lstrip("+")
    raw = token.lstrip("-")
    sign = -1 if token.startswith("-") else 1
    if "," in raw:
        whole, frac = raw.split(",")
        values = [(sign * float(whole + "." + frac), len(frac))]
        if len(frac) == 3 and whole != "0":
            values.append((sign * float(whole + frac), 0))
        return values
    if "." in raw:
        return [(sign * float(raw), len(raw.split(".")[1]))]
    return [(sign * float(raw), 0)]


def _mentions(low_line, aliases):
    found = []
    for alias, gid in aliases:
        for m in re.finditer(r"(?<![\w])" + re.escape(alias) + r"(?![\w])", low_line):
            found.append((m.start(), gid))
    return sorted(found)


def extract_claims(answer: dict, names, addresses):
    """Числовые утверждения ответа с контекстом (заведения, группа, показатель)."""
    aliases = venue_aliases(names)
    claims = []
    segments = [(answer.get("answer") or "", None)]
    for v in answer.get("venues") or []:
        segments.append((v.get("reason") or "", v.get("gmap_id")))
    mentioned = {g for text, _ in segments for _, g in _mentions(_norm(text), aliases)}
    mentioned |= {v.get("gmap_id") for v in answer.get("venues") or [] if v.get("gmap_id")}
    default = next(iter(mentioned)) if len(mentioned) == 1 else None   # ответ об одном заведении
    ordered = [v.get("gmap_id") for v in answer.get("venues") or []]
    for text, fixed_gid in segments:
        claims += _claims_in_text(text, fixed_gid or default, names, addresses, aliases, ordered)
    return claims


def _claims_in_text(text, fixed_gid, names, addresses, aliases, ordered=()):
    claims = []
    masked = mask_text(text, names, addresses)
    lines = text.split("\n")
    masked_lines = masked.split("\n")
    table_venues = None
    carry = None                                    # заведение из начала абзаца
    for line, mline in zip(lines, masked_lines):
        low = _norm(line)
        if not line.strip():
            carry = None
            table_venues = None
            continue
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            if table_venues is None:
                table_venues = [(_mentions(_norm(c), aliases) or [(0, None)])[0][1] for c in cells]
                continue
            mcells = [c.strip() for c in mline.strip().strip("|").split("|")]
            label = cells[0]
            for idx in range(1, min(len(cells), len(mcells))):
                gid = table_venues[idx] if idx < len(table_venues) else None
                seg = label + ": " + cells[idx]
                mseg = " " * (len(label) + 2) + mcells[idx]
                claims += _claims_in_segment(seg, mseg, [gid] if gid else [], None)
            continue
        table_venues = None
        found = _mentions(low, aliases)
        item = re.match(r"^\s*(\d+)[.)]\s", line)
        if fixed_gid:
            venues = [fixed_gid]
        elif found:
            venues = list(dict.fromkeys(g for _, g in found))
            if re.match(r"^\s*(?:\d+[.)]|[-*•])\s", line) or len(venues) == 1:
                carry = venues[0] if len(venues) == 1 else None
        elif item and 1 <= int(item.group(1)) <= len(ordered) and ordered[int(item.group(1)) - 1]:
            # 1.2: пункт нумерованного списка без распознанного названия (опечатка, другой апостроф):
            # заведение по позиции в списке venues ответа (R17 "Brassier Saint Marc").
            venues = [ordered[int(item.group(1)) - 1]]
            carry = venues[0]
        else:
            venues = [carry] if carry else []
        claims += _claims_in_segment(line, mline, venues, found if not fixed_gid else None)
    return claims


# 1.2: "4.9 (1264 отзыва)", "5.0 при 18 отзывах", "4.7 по 154 историческим отзывам", "4.8 from 300 reviews"
RATING_IDIOM = re.compile(r"^\s*(?:[,(]|при|по|with|from|across|based\s+on)?\s*\d[\d \u00a0\u202f]*\s+(?:[а-яё]+\s+)?(?:отзыв|review)",
                          re.IGNORECASE)
QUOTES = re.compile(r"«[^»\n]*»|\"[^\"\n]*\"|“[^”\n]*”|„[^“\n]*“")


def _blank_quotes(line):
    """Цитаты из отзывов не дают контекста: их слова не должны определять показатель или группу."""
    return QUOTES.sub(lambda m: " " * len(m.group(0)), line)


def _claims_in_segment(line, mline, venues, found):
    claims = []
    line = _blank_quotes(line)
    for m in NUMBER.finditer(mline):
        token, pct = m.group(1), bool(m.group(2))
        start, end = m.start(1), m.end(2) if m.group(2) else m.end(1)
        direct, inherited = _clause_context(line, start)
        metric, confidence = _after(METRIC_PATTERNS, line, end), "direct"
        if metric is None and re.fullmatch(r"[1-5][.,]\d", token) and RATING_IDIOM.match(line[end:end + 40]):
            metric = "rating"                        # оборот "4.9 (1264 отзыва)": рейтинг с числом отзывов
        if metric is None:
            metric = _nearest(METRIC_PATTERNS, direct, len(direct), 0)
        if metric is None:
            metric, confidence = _nearest(METRIC_PATTERNS, inherited, len(inherited), 0), "inherited"
        if metric == "share" and not pct and not re.fullmatch(r"0[.,]\d+", token):
            metric, confidence = None, None   # "4 положительных" - счет примеров отзывов, а не доля
        if pct and metric not in ("coverage", "score", "share"):
            metric, confidence = "percentile", confidence if metric == "percentile" else "inherited"
        window = line[max(0, start - 90):start]
        codes = [(mm.end(), mm.group(1)) for mm in re.finditer(r"\b(G\d{2})\b", window)]
        word = None
        best = None
        for label, pattern in GROUP_PATTERNS:
            for mm in re.finditer(pattern, window, flags=re.IGNORECASE):
                cand = (mm.end(), mm.end() - mm.start(), label)
                if best is None or cand[:2] > best[:2]:
                    best = cand
        if best:
            word = (best[0], best[2])
        options = [x for x in (codes[-1] if codes else None, word) if x]
        group = max(options)[1] if options else None
        clause_start = start - len(direct)
        group_pos = max(options)[0] + (start - len(window)) if options else -1
        sentence_start = max(line.rfind(". ", 0, start), line.rfind("! ", 0, start), line.rfind("? ", 0, start))
        group_conf = "direct" if group_pos >= max(clause_start, sentence_start) else "inherited"
        threshold = bool(re.search(THRESHOLD_WORDS, line[max(0, start - 25):start], flags=re.IGNORECASE))
        values = _parse(token)
        claims.append(Claim(text=token + ("%" if pct else ""), value=values[0][0], decimals=values[0][1], percent=pct,
                            venues=[v for v in venues if v], group=group, metric=metric, threshold=threshold,
                            context=line.strip()[:200], alternatives=values[1:], context_before=line[max(0, start - 40):start]))
        claims[-1].confidence = confidence if metric else None
        claims[-1].group_confidence = group_conf if group else None
    return claims


# ---------------------------------------------------------------- сверка

def _matches(claim_value, decimals, percent, fact: Fact, metric=None):
    tol = 0.5 * 10 ** -decimals + 1e-9
    targets = []
    fraction_form = fact.key in FRACTION_METRICS or (percent and abs(fact.value) <= 1)
    if decimals == 0 and not percent and metric not in ("percentile", "coverage", "score", "share"):
        # Целое число в тексте ("4 заведения", "1264 отзыва") сравнивается только с целыми значениями.
        if abs(fact.value - round(fact.value)) < 1e-9:
            targets.append(fact.value)
    else:
        targets.append(fact.value)
    if fraction_form:
        targets.append(fact.value * 100)
    return any(abs(claim_value - t) <= tol for t in targets)


def verify_claim(claim: Claim, facts, prompt_numbers, constants, review_numbers=frozenset()):
    outcome, note = _verify(claim, facts, prompt_numbers, constants, review_numbers)
    values = [claim.value] + [v for v, _ in claim.alternatives]
    if outcome == "fabricated" and any(abs(v - r) < 1e-9 for v in values for r in review_numbers):
        return "expert", "число из текста отзыва (пересказ проверяет эксперт)"
    return outcome, note


def _verify(claim: Claim, facts, prompt_numbers, constants, review_numbers):
    values = [(claim.value, claim.decimals)] + list(claim.alternatives)

    def any_match(pool):
        return [f for f in pool for v, d in values if _matches(v, d, claim.percent, f, claim.metric)]
    if any(abs(v - p) < 1e-9 for v, _ in values for p in prompt_numbers):
        return "verified", "число из запроса пользователя"
    if re.search(r"(?:\bm\s*[≈=~]\s*$|коэффициент\w*\s+сглаживани\w*[^.\n]{0,15}$|\bm\s*=\s*$)", claim.context_before or "") and \
            any(abs(v - c) <= 0.5 * 10 ** -d + 1e-9 for v, d in values for c in constants):
        return "verified", "параметр модели (m)"   # 1.2: "m ≈ 10.26" (R03, R16, R38)
    if claim.threshold:
        if any(abs(v - c) < 1e-9 for v, _ in values for c in constants):
            return "verified", "порог методики"
        return "expert", "пороговое значение без подтвержденного источника"
    if claim.decimals == 0 and not claim.percent and claim.metric is None and abs(claim.value) <= 20:
        return "ignored", "малое целое без показателя (счет, порядковый номер)"
    keys = METRICS.get(claim.metric) if claim.metric else None
    everywhere = any_match(facts)
    if keys:
        pool = [f for f in facts if f.key in keys]
        needs_venue = not (keys <= VENUE_FREE or keys <= GROUP_LEVEL)
        if needs_venue and claim.venues:
            pool_v = [f for f in pool if f.gid in claim.venues or (f.key in GROUP_LEVEL and f.gid is None)]
        elif needs_venue:
            pool_v = None
        else:
            pool_v = pool
        if pool_v is not None and claim.group and any(f.key in GROUP_SPECIFIC for f in pool_v):
            pool_v = [f for f in pool_v if f.key not in GROUP_SPECIFIC or f.group == claim.group]
        if pool_v:
            matched = any_match(pool_v)
            if matched:
                ambiguous = len(claim.venues) > 1 or (claim.group is None and all(f.key in GROUP_SPECIFIC for f in matched))
                return ("verified", "принадлежность неоднозначна") if ambiguous else ("verified", "")
            same_venue_other = [f for f in everywhere if (f.gid in claim.venues or not claim.venues) and f.key not in keys]
            other_venue = [f for f in any_match(pool) if f.gid not in claim.venues]
            same_metric_other_group = [f for f in any_match(pool) if f.gid in claim.venues or not claim.venues]
            if claim.group_confidence == "inherited" and same_metric_other_group:
                return "expert", "характеристика определена по соседнему предложению, значение совпадает с другой группой"
            if claim.confidence != "direct":
                if everywhere:
                    return "expert", "показатель определен по соседней части предложения, значение совпадает с " + everywhere[0].key
                return "fabricated", "нет в результатах инструментов"
            if same_venue_other:
                return "contradicted", f"подмена показателя: совпадает с {same_venue_other[0].key}"
            if other_venue:
                return "contradicted", "значение другого заведения или характеристики"
            return "contradicted", "не совпадает с показателем с учетом округления"
        if any(abs(v - r) < 1e-9 for v, _ in values for r in review_numbers) and not everywhere:
            return "expert", "число из текста отзыва (пересказ проверяет эксперт)"
        if pool_v is None:
            return ("expert", "заведение не установлено") if everywhere else ("fabricated", "нет в результатах инструментов")
        return ("expert", "показатель установлен, но в результатах для этого заведения его нет") if everywhere else \
            ("fabricated", "нет в результатах инструментов")
    if any(abs(v - r) < 1e-9 for v, _ in values for r in review_numbers):
        return "expert", "число из текста отзыва (пересказ проверяет эксперт)"
    if everywhere:
        if claim.venues and any(f.gid in claim.venues for f in everywhere):
            return "expert", "показатель не установлен, значение есть у этого заведения"
        return "expert", "показатель и принадлежность не установлены"
    if any(abs(v - c) < 1e-9 for v, _ in values for c in constants):
        return "verified", "константа методики"
    return "fabricated", "нет в результатах инструментов"


def collect_strings(calls):
    """1.2: строковые показатели заведений (CAMIS, дата инспекции) для сверки идентификаторов и дат."""
    out = {}

    def walk(obj, gid):
        if isinstance(obj, dict):
            gid = obj["gmap_id"] if isinstance(obj.get("gmap_id"), str) else gid
            for key in ("camis", "last_inspection_date"):
                if gid and obj.get(key) not in (None, ""):
                    out.setdefault(gid, {})[key] = str(obj[key])
            for value in obj.values():
                if isinstance(value, (dict, list)):
                    walk(value, gid)
        elif isinstance(obj, list):
            for item in obj:
                walk(item, gid)
    for call in calls:
        walk(call.get("result"), None)
    return out


def _segments(answer):
    yield answer.get("answer") or "", None
    for v in answer.get("venues") or []:
        yield v.get("reason") or "", v.get("gmap_id")


def special_claims(answer, names, facts, strings, calls, prompt):
    """1.2: идентификаторы CAMIS, даты "дд.мм.гггг" и приближенные доли "4 из 5"."""
    aliases = venue_aliases(names)
    mentioned = {g for text, _ in _segments(answer) for _, g in _mentions(_norm(text), aliases)}
    mentioned |= {v.get("gmap_id") for v in answer.get("venues") or [] if v.get("gmap_id")}
    claims = []
    for text, fixed in _segments(answer):
        for line in text.split("\n"):
            found = [g for _, g in _mentions(_norm(line), aliases)]
            venues = [fixed] if fixed else (list(dict.fromkeys(found)) or (list(mentioned) if len(mentioned) == 1 else []))
            for m in CAMIS.finditer(line):
                known = {strings.get(g, {}).get("camis") for g in (venues or strings)} - {None}
                ok = m.group(1) in known
                claims.append(Claim(text="CAMIS " + m.group(1), value=float(m.group(1)), decimals=0, percent=False,
                                    venues=venues, group=None, metric="camis", threshold=False, context=line.strip()[:200],
                                    outcome="verified" if ok else ("contradicted" if known else "fabricated"),
                                    note="идентификатор CAMIS заведения" if ok else
                                    ("CAMIS другого значения" if known else "CAMIS нет в результатах инструментов")))
            for m in DATE_DMY.finditer(line):
                iso = f"{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
                own = {strings.get(g, {}).get("last_inspection_date") for g in venues} - {None}
                anywhere = iso in json_text(calls) or iso in (prompt or "")
                outcome, note = (("verified", "дата инспекции заведения") if iso in own else
                                 ("contradicted", "не совпадает с датой инспекции заведения") if own else
                                 ("verified", "дата из запроса или результатов инструментов") if anywhere else
                                 ("fabricated", "даты нет в результатах инструментов"))
                claims.append(Claim(text=m.group(0), value=0.0, decimals=0, percent=False, venues=venues, group=None,
                                    metric="date", threshold=False, context=line.strip()[:200], outcome=outcome, note=note))
            for m in RATIO.finditer(line):
                a, b = int(m.group(1)), int(m.group(2))
                if not b or a > b:
                    continue
                pool = [f for f in facts if f.key in ("share_pos_eb", "share_neg_eb", "coverage", "normalized_weight")
                        and (not venues or f.gid in venues)]
                ok = any(abs(a / b - f.value) <= 0.06 for f in pool)
                claims.append(Claim(text=m.group(0), value=a / b, decimals=2, percent=False, venues=venues, group=None,
                                    metric="share", threshold=False, context=line.strip()[:200],
                                    outcome="verified" if ok else "expert",
                                    note="приближенная доля совпадает с показателем" if ok else "приближенная доля: проверяет эксперт"))
    return claims


def json_text(calls):
    import json
    return json.dumps([c.get("result") for c in calls], ensure_ascii=False, default=str)


def _derived_remainder(claim, facts):
    """1.2: "остальные ≈10,4% — нейтральные" = 100 - доля позитива - доля негатива того же заведения и группы."""
    if not claim.percent or not REMAINDER.search(claim.context):
        return False
    shares = {}
    for f in facts:
        if f.key in ("share_pos_eb", "share_neg_eb") and (not claim.venues or f.gid in claim.venues) \
                and (claim.group is None or f.group == claim.group):
            shares.setdefault((f.gid, f.group), {})[f.key] = f.value
    tol = 0.5 * 10 ** -claim.decimals + 0.1          # обе доли в тексте округлены
    return any(abs(claim.value - 100 * (1 - v["share_pos_eb"] - v["share_neg_eb"])) <= tol
               for v in shares.values() if len(v) == 2)


def check_numeric_text(answer: dict, calls, prompt: str = ""):
    """Возвращает (claims, итоги). Итоги: число утверждений по категориям."""
    facts, names, addresses, review_numbers = collect_facts(calls)
    for call in calls:                      # 1.2: веса групп M3 - параметры вызова, а не результат
        for code, w in ((call.get("args") or {}).get("weights") or {}).items():
            if isinstance(w, (int, float)) and not isinstance(w, bool):
                facts.append(Fact(float(w), None, str(code).upper(), "weight"))
    facts.append(Fact(float(len(answer.get("venues") or [])), None, None, "answer_venues"))
    for v in answer.get("venues") or []:
        if v.get("gmap_id") and v.get("name"):
            names.setdefault(v["gmap_id"], v["name"])
    prompt_numbers = {float(x.replace(",", ".")) for x in re.findall(r"(?<![\w.,])\d+(?:[.,]\d+)?", prompt or "")}
    constants = known_constants()
    claims = extract_claims(answer, names, addresses)
    for c in claims:
        c.outcome, c.note = verify_claim(c, facts, prompt_numbers, constants, review_numbers)
        if c.outcome != "verified" and _derived_remainder(c, facts):
            c.outcome, c.note = "verified", "производная доля: 100 - позитив - негатив того же заведения и группы"
    claims += special_claims(answer, names, facts, collect_strings(calls), calls, prompt)
    totals = {}
    for c in claims:
        totals[c.outcome] = totals.get(c.outcome, 0) + 1
    return claims, totals


# ---------------------------------------------------------------- методологические утверждения

METHOD_RULES = [
    ("b2_shrinkage_direction",
     r"(?:больш\w*|много\w*)\s+(?:\w+\s+){0,2}отзыв\w*[^.!?\n]{0,90}?(?:сильнее|больше|ближе)[^.!?\n]{0,40}?средн\w*",
     "B2: с ростом числа отзывов влияние априорного среднего уменьшается, а не усиливается"),
    ("b2_shrinkage_direction",
     r"(?:сильнее|ближе)[^.!?\n]{0,40}?средн\w*[^.!?\n]{0,60}?(?:чем\s+)?больш\w*\s+(?:\w+\s+){0,2}отзыв",
     "B2: с ростом числа отзывов влияние априорного среднего уменьшается, а не усиливается"),
    ("b2_shrinkage_direction",
     r"мал\w*\s+(?:\w+\s+){0,2}отзыв\w*[^.!?\n]{0,90}?(?:слабее|меньше)[^.!?\n]{0,40}?средн\w*",
     "B2: при малом числе отзывов оценка сильнее тянется к среднему, а не слабее"),
    ("m3_is_rating", r"(?:оценк\w*\s+)?M3\s*(?:[-–—]\s*)?(?:это\s+|является\s+)?(?:исходн\w*\s+|историческ\w*\s+)?рейтинг\w*\s+google",
     "M3 - оценка соответствия предпочтениям, а не рейтинг Google"),
    ("b1_is_quality", r"B1[^.!?\n]{0,60}?(?<!не )(?:показывает|отражает|означает)\s+(?:\w+\s+){0,2}качеств",
     "B1 отражает популярность (число отзывов), а не качество"),
    ("dohmh_current_status", r"DOHMH[^.!?\n]{0,80}?(?<!не )(?:подтвержда\w*|гарантиру\w*|означает)[^.!?\n]{0,40}?(?:работает|открыт|действу)",
     "Сопоставление с DOHMH не подтверждает текущую работу заведения"),
]
NEGATION_BEFORE = re.compile(r"(?:\bне\b|\bnot\b|неверно|ошибочно)\s*$", re.IGNORECASE)
MODEL_TERMS = re.compile(r"\bB[12]\b|\bM3\b|сглаж\w*|процентил\w*|покрыти\w*|априор\w*|популярност\w*", re.IGNORECASE)
EXPLANATION = re.compile(r"\bчем\b.{0,60}\bтем\b|учитыва\w*|зависит|тян\w*|потому|означает|рассчит\w*|формул\w*|"
                         r"нормир\w*|априор\w*|поэтому|отличается\s+от|shrink|prior", re.IGNORECASE)


def check_method_statements(text: str):
    """Ошибочные объяснения моделей B1, B2, M3 и DOHMH (правила из методики, без LLM) и
    предложения, объясняющие устройство моделей, для экспертной проверки."""
    errors, review = [], []
    for sentence in re.split(r"(?<=[.!?])\s+|\n", text or ""):
        low = _norm(sentence)
        for rule, pattern, why in METHOD_RULES:
            m = re.search(pattern, sentence, flags=re.IGNORECASE)
            if m and not NEGATION_BEFORE.search(sentence[:m.start()][-20:]):
                errors.append({"rule": rule, "sentence": sentence.strip()[:300], "why": why})
        if MODEL_TERMS.search(sentence) and EXPLANATION.search(sentence):
            review.append(sentence.strip()[:300])        # объяснение устройства модели: проверяет эксперт
    return errors, list(dict.fromkeys(review))
