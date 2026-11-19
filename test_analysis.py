"""Тесты для модуля analysis.py.

Запуск: pytest test_analysis.py -v
"""

import math
import pytest

from analysis import (
    log_likelihood, chi_square, log_ratio,
    significance_level, lexical_metrics,
    kwic, collocations, compare_frequencies,
)


class TestLogLikelihood:
    def test_identical_proportions(self):
        # 10/100 vs 10/100 — нет разницы
        assert log_likelihood(10, 90, 10, 90) == pytest.approx(0.0, abs=1e-9)

    def test_different_proportions(self):
        # 10/100 vs 30/100 — большая разница (p<0.001)
        g2 = log_likelihood(10, 90, 30, 70)
        assert g2 > 10.83

    def test_zero_in_one_corpus(self):
        g2 = log_likelihood(0, 100, 10, 90)
        assert g2 > 0

    def test_all_zero(self):
        assert log_likelihood(0, 0, 0, 0) == 0.0


class TestChiSquare:
    def test_identical(self):
        assert chi_square(10, 90, 10, 90) == pytest.approx(0.0, abs=1e-9)

    def test_different(self):
        assert chi_square(10, 90, 30, 70) > 0

    def test_zero(self):
        assert chi_square(0, 0, 0, 0) == 0.0


class TestLogRatio:
    def test_symmetric(self):
        lr1 = log_ratio(10, 100, 5, 100)
        lr2 = log_ratio(5, 100, 10, 100)
        assert lr1 == pytest.approx(-lr2, abs=1e-9)

    def test_equal(self):
        assert log_ratio(10, 100, 10, 100) == pytest.approx(0.0, abs=1e-9)

    def test_direction(self):
        assert log_ratio(20, 100, 5, 100) > 0
        assert log_ratio(5, 100, 20, 100) < 0


class TestSignificance:
    def test_levels(self):
        assert significance_level(0.0) == "н.з."
        assert significance_level(3.0) == "н.з."
        assert significance_level(4.0) == "p<0.05"
        assert significance_level(7.0) == "p<0.01"
        assert significance_level(11.0) == "p<0.001"
        assert significance_level(100.0) == "p<0.001"


class TestLexicalMetrics:
    def test_simple(self):
        m = lexical_metrics([5, 3, 2])
        assert m['N'] == 10
        assert m['V'] == 3
        assert m['TTR'] == pytest.approx(0.3)

    def test_empty(self):
        m = lexical_metrics([])
        assert m['N'] == 0
        assert m['V'] == 0
        assert m['TTR'] == 0.0

    def test_one_word(self):
        m = lexical_metrics([10])
        assert m['N'] == 10
        assert m['V'] == 1
        assert m['TTR'] == pytest.approx(0.1)

    def test_dict_input(self):
        m = lexical_metrics({'a': 5, 'b': 3, 'c': 2})
        assert m['N'] == 10
        assert m['V'] == 3

    def test_herdan_guiraud(self):
        m = lexical_metrics([10, 10, 10])
        assert m['Herdan'] > 0
        assert m['Guiraud'] > 0


class TestKWIC:
    def test_simple(self):
        text = "один два три четыре пять шесть семь"
        res = kwic(text, "четыре", window=2)
        assert len(res) == 1
        assert res[0]['match'] == "четыре"
        assert "два" in res[0]['left']
        assert "пять" in res[0]['right']

    def test_case_insensitive(self):
        res = kwic("Один Два Три", "два", window=1)
        assert len(res) == 1

    def test_not_found(self):
        assert kwic("один два три", "нет", window=1) == []

    def test_empty_text(self):
        assert kwic("", "слово", window=1) == []

    def test_numbers_in_context(self):
        text = "Был уже вечер, и ровно за 5 часов мы отмахали более 120 км."
        res = kwic(text, "часов", window=5)
        assert len(res) == 1
        assert "5" in res[0]['left']
        assert "120" in res[0]['right']

    def test_punctuation_preserved(self):
        text = "один, два, три, четыре"
        res = kwic(text, "три", window=2)
        assert len(res) == 1
        assert "два," in res[0]['left']     
        assert "четыре" in res[0]['right']

    def test_numbers_searchable(self):
        text = "встреча в 12 часов"
        res = kwic(text, "12", window=1)
        assert len(res) == 1
        assert res[0]['match'] == "12"


class TestCollocations:
    def test_bigrams(self):
        text = "a b c a b c a b d"
        res = collocations(text, n=2, min_freq=2,
                           min_unigram_freq=1, metric='frequency')
        ngrams = [r['ngram'] for r in res]
        assert ('a', 'b') in ngrams

    def test_empty_text(self):
        assert collocations("", n=2) == []

    def test_short_text(self):
        # короче n — пусто
        assert collocations("одно", n=2) == []


class TestCompareFrequencies:
    def test_basic(self):
        import pandas as pd
        df1 = pd.DataFrame({'N-грамма': ['a', 'b'], 'F': [10, 5], 'Ранг': [1, 2]})
        df2 = pd.DataFrame({'N-грамма': ['a', 'c'], 'F': [20, 5], 'Ранг': [1, 2]})
        rows = compare_frequencies(df1, df2)
        words = {r['word']: r for r in rows}
        assert 'a' in words and 'b' in words and 'c' in words
        assert words['b']['direction'] == 'only1'
        assert words['c']['direction'] == 'only2'
        assert words['a']['direction'] == 'both'

    def test_ll_present(self):
        import pandas as pd
        df1 = pd.DataFrame({'N-грамма': ['x'], 'F': [50], 'Ранг': [1]})
        df2 = pd.DataFrame({'N-грамма': ['x'], 'F': [50], 'Ранг': [1]})
        rows = compare_frequencies(df1, df2)
        assert rows[0]['LL'] == pytest.approx(0.0, abs=1e-6)
