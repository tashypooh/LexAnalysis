"""Статистический анализ текста: LL, χ², log-ratio, метрики, KWIC, коллокации.

Модуль не зависит от PyQt5 — все функции можно тестировать отдельно.
"""

import math
import re
from collections import Counter


# ---------- Статистическая значимость различий ----------

def log_likelihood(a: float, b: float, c: float, d: float) -> float:
    """Log-likelihood (G²) для таблицы 2×2.

    a — частота слова в корпусе 1
    b — N1 - a (остальные токены корпуса 1)
    c — частота слова в корпусе 2
    d — N2 - c (остальные токены корпуса 2)
    """
    n = a + b + c + d
    if n == 0:
        return 0.0
    e_a = (a + b) * (a + c) / n
    e_b = (a + b) * (b + d) / n
    e_c = (c + d) * (a + c) / n
    e_d = (c + d) * (b + d) / n

    total = 0.0
    for o, e in ((a, e_a), (b, e_b), (c, e_c), (d, e_d)):
        if o > 0 and e > 0:
            total += o * math.log(o / e)
    return 2.0 * total


def chi_square(a: float, b: float, c: float, d: float) -> float:
    """χ² Пирсона для таблицы 2×2 (без поправки Йейтса)."""
    n = a + b + c + d
    if n == 0:
        return 0.0
    e_a = (a + b) * (a + c) / n
    e_b = (a + b) * (b + d) / n
    e_c = (c + d) * (a + c) / n
    e_d = (c + d) * (b + d) / n

    total = 0.0
    for o, e in ((a, e_a), (b, e_b), (c, e_c), (d, e_d)):
        if e > 0:
            total += (o - e) ** 2 / e
    return total


def log_ratio(a: float, n1: float, c: float, n2: float) -> float:
    """Log-ratio (log2) — величина различия частот. Сглаживание add-0.5.

    Положительное: чаще в корпусе 1. Отрицательное: чаще в корпусе 2.
    """
    f1 = (a + 0.5) / (n1 + 1)
    f2 = (c + 0.5) / (n2 + 1)
    return math.log2(f1 / f2)


def significance_level(g2: float) -> str:
    """Категория значимости по LL (df=1)."""
    if g2 >= 10.83:
        return "p<0.001"
    if g2 >= 6.63:
        return "p<0.01"
    if g2 >= 3.84:
        return "p<0.05"
    return "н.з."


def compare_frequencies(df1, df2, word_col='N-грамма', freq_col='F'):
    """Сравнить два частотных списка (pandas.DataFrame).

    Возвращает list of dict: word, F1, F2, N1, N2, LL, chi2, log_ratio,
    significance, direction ('both' | 'only1' | 'only2').
    """
    import pandas as pd  # локальный импорт: не нужен для чистых функций

    d1 = df1[[word_col, freq_col]].copy()
    d2 = df2[[word_col, freq_col]].copy()
    d1.columns = ['word', 'F1']
    d2.columns = ['word', 'F2']

    n1 = int(d1['F1'].sum())
    n2 = int(d2['F2'].sum())

    merged = d1.merge(d2, on='word', how='outer').fillna(0)
    merged['F1'] = merged['F1'].astype(int)
    merged['F2'] = merged['F2'].astype(int)

    rows = []
    for _, r in merged.iterrows():
        a = int(r['F1'])
        c = int(r['F2'])
        b = n1 - a
        d = n2 - c

        g2 = log_likelihood(a, b, c, d)
        chi = chi_square(a, b, c, d)
        lr = log_ratio(a, n1, c, n2)

        if a > 0 and c > 0:
            direction = 'both'
        elif a > 0:
            direction = 'only1'
        else:
            direction = 'only2'

        rows.append({
            'word': r['word'],
            'F1': a,
            'F2': c,
            'N1': n1,
            'N2': n2,
            'LL': round(g2, 2),
            'chi2': round(chi, 2),
            'log_ratio': round(lr, 3),
            'significance': significance_level(g2),
            'direction': direction,
        })
    return rows


# ---------- Метрики лексического разнообразия ----------

def lexical_metrics(counts) -> dict:
    """Метрики лексического разнообразия.

    counts — dict word→freq или list частот.
    """
    if isinstance(counts, dict):
        counts = list(counts.values())
    counts = [int(c) for c in counts if c > 0]
    N = sum(counts)
    V = len(counts)

    if N == 0 or V == 0:
        return {'N': 0, 'V': 0, 'TTR': 0.0, 'Herdan': 0.0,
                'Guiraud': 0.0, 'Simpson': 0.0, 'Shannon': 0.0}

    ttr = V / N
    herdan = math.log(V) / math.log(N) if V > 1 and N > 1 else 0.0
    guiraud = V / math.sqrt(N)

    # Simpson D (вероятность совпадения двух случайных токенов); ниже = разнообразнее
    simpson_d = sum(n * (n - 1) for n in counts) / (N * (N - 1)) if N > 1 else 0.0
    simpson_diversity = 1.0 - simpson_d

    # Shannon entropy (биты)
    shannon = -sum((n / N) * math.log2(n / N) for n in counts if n > 0)

    return {
        'N': N,
        'V': V,
        'TTR': ttr,
        'Herdan': herdan,
        'Guiraud': guiraud,
        'Simpson': simpson_diversity,
        'Shannon': shannon,
    }


# ---------- KWIC ----------

# «Лексические» токены — только буквы (для коллокаций и лемматизации).
_TOKEN_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)

# «Широкие» токены — буквы и цифры (для KWIC: поиск «12» тоже возможен).
_KWIC_TOKEN_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)


def tokenize(text: str):
    """Возвращает список (start_pos, word). Только буквенные токены."""
    return [(m.start(), m.group()) for m in _TOKEN_RE.finditer(text)]


def kwic_tokenize(text: str):
    """Возвращает список (start_pos, word). Буквы + цифры (для KWIC)."""
    return [(m.start(), m.group()) for m in _KWIC_TOKEN_RE.finditer(text)]


def kwic(text: str, query: str, window: int = 5,
         case_sensitive: bool = False, max_results: int = 500):
    """Вхождения query в text с контекстом ±window слов.

    Используется kwic_tokenize, чтобы можно было искать и числа.
    Контекст — «сырой» срез исходного текста, поэтому знаки препинания,
    числа и прочие не-токенные символы сохраняются.
    """
    tokens = kwic_tokenize(text)
    if not tokens:
        return []
    words = [w for _, w in tokens]

    q = query if case_sensitive else query.lower()
    matches = []
    for i, w in enumerate(words):
        ww = w if case_sensitive else w.lower()
        if ww == q:
            matches.append(i)

    n = len(tokens)
    results = []
    for i in matches[:max_results]:
        left_idx = max(0, i - window)
        right_idx = min(n, i + window + 1)

        match_start = tokens[i][0]
        match_end = match_start + len(tokens[i][1])
        left_start = tokens[left_idx][0]
        right_end = tokens[right_idx - 1][0] + len(tokens[right_idx - 1][1])

        results.append({
            'left': text[left_start:match_start].strip(),
            'match': text[match_start:match_end],
            'right': text[match_end:right_end].strip(),
            'char_pos': match_start,
            'token_index': i,
        })
    return results


# ---------- Коллокации ----------

def collocations(text: str, n: int = 2, min_freq: int = 3,
                 min_unigram_freq: int = 2, metric: str = 'pmi',
                 top_k: int = 100):
    """n-граммы, ранжированные по PMI / t-score / частоте."""
    tokens = [w.lower() for _, w in tokenize(text)]
    total = len(tokens)
    if total < n:
        return []

    unigrams = Counter(tokens)
    ngrams = Counter()
    for i in range(total - n + 1):
        ngrams[tuple(tokens[i:i + n])] += 1

    results = []
    for ng, count in ngrams.items():
        if count < min_freq:
            continue
        if any(unigrams[w] < min_unigram_freq for w in ng):
            continue

        p_prod = 1.0
        for w in ng:
            p_prod *= unigrams[w] / total

        if metric == 'pmi':
            p_ng = count / (total - n + 1)
            score = math.log2(p_ng / p_prod) if p_prod > 0 else 0.0
        elif metric == 't-score':
            expected = p_prod * (total - n + 1)
            score = (count - expected) / math.sqrt(count) if count > 0 else 0.0
        else:  # frequency
            score = float(count)

        results.append({'ngram': ng, 'freq': count, 'score': round(score, 4)})

    results.sort(key=lambda x: -x['score'])
    return results[:top_k]