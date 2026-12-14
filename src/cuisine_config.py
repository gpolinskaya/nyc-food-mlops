"""Справочник кухонь D3 и правила нормализации поисковых запросов.

Региональные объединения являются инженерными правилами поиска,
а не новой классификацией V4. Исходные категории не изменяются.
"""

MAX_CUISINES = 10
MAX_CUISINE_LENGTH = 100

# Английские названия без суффикса restaurant и русские синонимы.
_CUISINE_NAMES = {
    'American': 'американская|американский',
    'Italian': 'итальянская|итальянский',
    'Chinese': 'китайская|китайский',
    'Mexican': 'мексиканская|мексиканский',
    'Japanese': 'японская|японский',
    'Asian': 'азиатская|азиатский',
    'Mediterranean': 'средиземноморская|средиземноморский',
    'Latin American': 'латиноамериканская|латиноамериканский',
    'Thai': 'тайская|тайский',
    'Indian': 'индийская|индийский',
    'French': 'французская|французский',
    'Dominican': 'доминиканская|доминиканский',
    'Korean': 'корейская|корейский',
    'Jamaican': 'ямайская|ямайский',
    'Caribbean': 'карибская|карибский',
    'Middle Eastern': 'ближневосточная|ближневосточный',
    'Spanish': 'испанская|испанский',
    'Greek': 'греческая|греческий',
    'Cajun': 'каджунская|каджунский',
    'Vietnamese': 'вьетнамская|вьетнамский',
    'Mixed': 'смешанная|смешанный',
    'European': 'европейская|европейский',
    'Colombian': 'колумбийская|колумбийский',
    'Peruvian': 'перуанская|перуанский',
    'Turkish': 'турецкая|турецкий',
    'Soul food': 'соул фуд|соул-фуд',
    'Irish': 'ирландская|ирландский',
    'Southeast Asian': 'юго-восточная азиатская|юго-восточноазиатская|юго-восточноазиатский',
    'Ecuadorian': 'эквадорская|эквадорский',
    'Cuban': 'кубинская|кубинский',
    'Russian': 'русская|русский|российская|российский',
    'South Asian': 'южноазиатская|южноазиатский',
    'Hawaiian': 'гавайская|гавайский',
    'Taiwanese': 'тайваньская|тайваньский',
    'Brazilian': 'бразильская|бразильский',
    'Bangladeshi': 'бангладешская|бангладешский',
    'Belgian': 'бельгийская|бельгийский',
    'Puerto Rican': 'пуэрториканская|пуэрториканский',
    'Israeli': 'израильская|израильский',
    'South American': 'южноамериканская|южноамериканский',
    'West African': 'западноафриканская|западноафриканский',
    'Filipino': 'филиппинская|филиппинский',
    'Haitian': 'гаитянская|гаитянский',
    'Eastern European': 'восточноевропейская|восточноевропейский',
    'Salvadoran': 'сальвадорская|сальвадорский',
    'Malaysian': 'малайзийская|малайзийский',
    'Uzbeki': 'узбекская|узбекский|uzbek',
    'Lebanese': 'ливанская|ливанский',
    'Pan-Asian': 'паназиатская|паназиатский|пан-азиатская',
    'Nepalese': 'непальская|непальский|nepali',
    'German': 'немецкая|немецкий',
    'African': 'африканская|африканский',
    'Australian': 'австралийская|австралийский',
    'British': 'британская|британский|английская|английский',
    'Moroccan': 'марокканская|марокканский',
    'Venezuelan': 'венесуэльская|венесуэльский',
    'Georgian': 'грузинская|грузинский',
    'Polish': 'польская|польский',
    'Argentinian': 'аргентинская|аргентинский|argentine',
    'Afghani': 'афганская|афганский|afghan',
    'Modern European': 'современная европейская|современный европейский',
    'Ethiopian': 'эфиопская|эфиопский',
    'Jewish': 'еврейская|еврейский',
    'Creole': 'креольская|креольский',
    'Egyptian': 'египетская|египетский',
    'Austrian': 'австрийская|австрийский',
    'Pan-Latin': 'панлатиноамериканская|панлатиноамериканский|пан-латинская',
    'Portuguese': 'португальская|португальский',
    'Ukrainian': 'украинская|украинский',
    'Indonesian': 'индонезийская|индонезийский',
    'Continental': 'континентальная|континентальный',
    'Persian': 'персидская|персидский|иранская|иранский|iranian',
    'Yemenite': 'йеменская|йеменский|yemeni',
    'Guatemalan': 'гватемальская|гватемальский',
    'Scandinavian': 'скандинавская|скандинавский',
    'Uruguayan': 'уругвайская|уругвайский',
    'Central American': 'центральноамериканская|центральноамериканский',
    'Czech': 'чешская|чешский',
    'Sri Lankan': 'шри-ланкийская|шри-ланкийский',
    'Burmese': 'бирманская|бирманский|мьянманская',
    'Syrian': 'сирийская|сирийский',
    'Tibetan': 'тибетская|тибетский',
    'Armenian': 'армянская|армянский',
    'Romanian': 'румынская|румынский',
    'Singaporean': 'сингапурская|сингапурский',
    'Cambodian': 'камбоджийская|камбоджийский',
    'Chilean': 'чилийская|чилийский',
    'North African': 'североафриканская|североафриканский',
    'Swiss': 'швейцарская|швейцарский',
    'Croatian': 'хорватская|хорватский',
    'Hungarian': 'венгерская|венгерский',
    'Pakistani': 'пакистанская|пакистанский',
    'Paraguayan': 'парагвайская|парагвайский',
    'Serbian': 'сербская|сербский',
    'South African': 'южноафриканская|южноафриканский',
    'Swedish': 'шведская|шведский',
    'Canadian': 'канадская|канадский',
    'Kazakhstani': 'казахская|казахский|казахстанская|казахстанский|kazakh',
    'Laotian': 'лаосская|лаосский|lao',
    'East African': 'восточноафриканская|восточноафриканский',
    'Eritrean': 'эритрейская|эритрейский',
    'Lithuanian': 'литовская|литовский',
    'New Zealand': 'новозеландская|новозеландский',
    'Nicaraguan': 'никарагуанская|никарагуанский',
    'Polynesian': 'полинезийская|полинезийский',
}

CUISINE_CATEGORIES = {
    name: name if name == 'Mixed' else f'{name} restaurant'
    for name in _CUISINE_NAMES
}

# Дополнительная поисковая группа, которой нет в исходном поле cuisine.
_VIRTUAL_NAMES = {'East Asian': 'восточноазиатская|восточноазиатский'}

# Члены групп задаются каноническими названиями. Раскрытие рекурсивное.
# Пересечения допустимы: например, греческая кухня входит в Европу
# и Средиземноморье. Mixed не входит ни в одну группу.
CUISINE_REGIONS = {
    'East Asian': ('Chinese', 'Japanese', 'Korean', 'Taiwanese'),
    'Southeast Asian': ('Thai', 'Vietnamese', 'Malaysian', 'Filipino',
                        'Indonesian', 'Singaporean', 'Cambodian', 'Burmese', 'Laotian'),
    'South Asian': ('Indian', 'Pakistani', 'Bangladeshi', 'Nepalese', 'Sri Lankan'),
    'Asian': ('Pan-Asian', 'East Asian', 'Southeast Asian', 'South Asian',
              'Tibetan', 'Uzbeki', 'Kazakhstani', 'Afghani', 'Middle Eastern', 'Armenian', 'Georgian'),
    'Eastern European': ('Russian', 'Ukrainian', 'Polish', 'Romanian', 'Czech',
                         'Hungarian', 'Lithuanian', 'Serbian', 'Croatian'),
    'Scandinavian': ('Swedish',),
    'European': ('Modern European', 'Continental', 'Eastern European', 'Scandinavian',
                 'Italian', 'French', 'Spanish', 'Greek', 'Portuguese', 'Irish',
                 'British', 'German', 'Belgian', 'Austrian', 'Swiss'),
    'Mediterranean': ('Italian', 'Greek', 'Spanish', 'French', 'Turkish',
                      'Lebanese', 'Israeli', 'Syrian', 'Egyptian', 'Moroccan', 'Croatian'),
    'South American': ('Colombian', 'Peruvian', 'Ecuadorian', 'Brazilian',
                       'Venezuelan', 'Argentinian', 'Uruguayan', 'Chilean', 'Paraguayan'),
    'Central American': ('Salvadoran', 'Guatemalan', 'Nicaraguan'),
    'Caribbean': ('Dominican', 'Jamaican', 'Cuban', 'Puerto Rican', 'Haitian'),
    'Latin American': ('Pan-Latin', 'Mexican', 'South American', 'Central American',
                       'Dominican', 'Cuban', 'Puerto Rican', 'Haitian'),
    'Middle Eastern': ('Turkish', 'Lebanese', 'Israeli', 'Persian', 'Syrian', 'Yemenite', 'Egyptian'),
    'North African': ('Moroccan', 'Egyptian'),
    'East African': ('Ethiopian', 'Eritrean'),
    'African': ('West African', 'East African', 'North African', 'South African'),
}


def _normalize_name(value: str) -> str:
    """Нормализовать регистр, пробелы, ё и распространенные виды дефисов."""
    value = value.casefold().replace('ё', 'е')
    for dash in ('\u2010', '\u2011', '\u2013', '\u2014', '\u2212'):
        value = value.replace(dash, '-')
    return ' '.join(value.split())


def _build_aliases() -> dict[str, str]:
    aliases = {}
    for name, synonyms in {**_CUISINE_NAMES, **_VIRTUAL_NAMES}.items():
        variants = [name, *synonyms.split('|')]
        for variant in variants:
            for suffix in ('', ' restaurant', ' cuisine', ' кухня', ' ресторан'):
                key = _normalize_name(variant + suffix)
                if key in aliases and aliases[key] != name:
                    raise ValueError(f'Конфликт синонимов кухни: {key}')
                aliases[key] = name
    return aliases


CUISINE_ALIASES = _build_aliases()


def _expand_region(name: str) -> set[str]:
    """Вернуть исходные категории, включая собственную категорию региона."""
    categories = {CUISINE_CATEGORIES[name]} if name in CUISINE_CATEGORIES else set()
    for child in CUISINE_REGIONS.get(name, ()):
        categories.update(_expand_region(child))
    return categories


def normalize_cuisines(cuisines: list[str] | None) -> list[str] | None:
    """Преобразовать список кухонь в отсортированные категории Google.

    None означает отсутствие фильтра. Пустой список и неизвестные
    названия вызывают ValueError. Региональные запросы раскрываются
    в набор категорий. Лимит действует до раскрытия регионов.
    """
    if cuisines is None:
        return None
    if not isinstance(cuisines, list) or not 1 <= len(cuisines) <= MAX_CUISINES:
        raise ValueError(f'Укажите список от 1 до {MAX_CUISINES} кухонь' + (
            region_hint(cuisines) if isinstance(cuisines, list) and len(cuisines) > MAX_CUISINES else ''))

    categories = set()
    for value in cuisines:
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_CUISINE_LENGTH:
            raise ValueError('Некорректное название кухни')
        key = _normalize_name(value)
        name = CUISINE_ALIASES.get(key)
        if name is None:
            raise ValueError(f'Неизвестная кухня: {value.strip()}')
        categories.update(_expand_region(name))
    return sorted(categories)


REGION_HINT_NAMES = ('Asian', 'East Asian', 'Southeast Asian', 'South Asian', 'European', 'Eastern European',
                     'Mediterranean', 'Latin American', 'South American', 'Central American', 'Caribbean',
                     'Middle Eastern', 'African')


def region_hint(cuisines) -> str:
    """Подсказка при превышении лимита (V2.6, сценарий R14 Real Eval): вместо перечня национальных
    кухонь передать одну региональную категорию. Классификация и раскрытие регионов не меняются."""
    names = set()
    for value in cuisines:
        if isinstance(value, str):
            name = CUISINE_ALIASES.get(_normalize_name(value))
            if name:
                names.add(name)
    covering = [r for r in REGION_HINT_NAMES if len(names) > 1 and names <= ({r} | _region_names(r))]
    best = min(covering, key=lambda r: len(_region_names(r))) if covering else None
    text = ('. Для направления кухни передайте одну региональную категорию, она раскрывается в национальные '
            'кухни автоматически: ' + ', '.join(REGION_HINT_NAMES) + '.')
    if best:
        text += f' Все перечисленные кухни входят в категорию {best}: используйте cuisines=["{best}"].'
    return text + ' Остальные фильтры вызова сохраните без изменений.'


def _region_names(region: str) -> set[str]:
    out = set()
    for child in CUISINE_REGIONS.get(region, ()):
        out |= {child} | _region_names(child)
    return out
