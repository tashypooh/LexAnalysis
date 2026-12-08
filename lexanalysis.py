import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import pymorphy3
import re
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from wordcloud import WordCloud
from collections import Counter
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QGroupBox, QGridLayout,
    QMessageBox, QFrame, QRadioButton, QDialog, QDialogButtonBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QComboBox,
    QLineEdit, QSpinBox, QScrollArea, QTabWidget, QCheckBox,
    QSizePolicy, QAbstractItemView,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QPixmap, QFontDatabase

from analysis import compare_frequencies, lexical_metrics, kwic, collocations


def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


plt.rcParams['font.sans-serif'] = ['Libron']
plt.rcParams['axes.unicode_minus'] = False


def _contrast_text(hex_bg):
    """Возвращает '#2D3A47' на светлом фоне и 'white' на тёмном."""
    r = int(hex_bg[1:3], 16)
    g = int(hex_bg[3:5], 16)
    b = int(hex_bg[5:7], 16)

    def ch(c):
        c /= 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    L = 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)
    return 'white' if L < 0.3 else '#2D3A47'

REF_W, REF_H = 1920, 1000


class ScalableImageLabel(QLabel):
    """QLabel, который сам масштабирует pixmap под свой размер, сохраняя пропорции."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._orig = QPixmap()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(80, 80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_original(self, pixmap: QPixmap):
        self._orig = pixmap
        self._rescale()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self):
        if self._orig.isNull():
            return
        w, h = self.width(), self.height()
        if w < 2 or h < 2:
            return
        super().setPixmap(
            self._orig.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        
# ---------- Переводы ----------
I18N = {
    'ru': {
        'window_title': 'LexAnalysis',
        'app_title': '─── LexAnalysis ───',
        'theme_light': '☀',
        'theme_dark': '🌙',
        'result_placeholder': 'Результаты будут отображаться здесь',
        'lang_ru': 'RU',
        'lang_en': 'EN',
        'stats_group': 'Статистика',
        'stat_total': 'Всего слов {}: {}',
        'stat_unique': 'Уникальных слов {}: {}',
        'stat_most_freq': 'Наиболее частотное слово {}: {}',
        'tab_overview': 'Обзор',
        'tab_comparison': 'Сравнение',
        'tab_metrics': 'Метрики',
        'tab_contexts': 'Контексты',
        'load_group': 'Загрузка данных',
        'radio_ancient': 'Рукопись',
        'radio_modern': 'Другое',
        'btn_load_1': 'Загрузить файл 1',
        'btn_load_2': 'Загрузить файл 2',
        'btn_export_xlsx': 'Выгрузить в Excel',
        'file_not_loaded': 'Файл {} не загружен',
        'file_loaded_with_text': '✅ {} (текст сохранён)',
        'file_loaded_no_text': '✅ {} (только таблица)',
        'file_error': 'Ошибка загрузки',
        'clouds_group': 'Облака слов',
        'choose_file': 'Выберите файл:',
        'file_1': 'Файл 1',
        'file_2': 'Файл 2',
        'cloud_all': 'Все слова',
        'cloud_unique': 'Уникальные слова',
        'cloud_compare': 'Сравнительное облако',
        'graphs_group': 'Графики',
        'graph_pie': 'Общее количество слов',
        'graph_bar': 'Уникальные и общие слова',
        'graph_top': 'Топ-10 частотных слов',
        'graph_zipf': 'Сравнение ранга и частоты',
        'graph_hist': 'Гистограмма распределения',
        'graph_rank': 'Разница в частоте',
        'comparison_group': 'Сравнительный анализ частот',
        'comparison_info': (
            'Сравнение частоты слов в двух файлах с помощью:\n'
            '• Log-likelihood (G²) – значимость различий\n'
            '• χ² Пирсона – независимость появления слова от принадлежности к тексту\n'
            '• log₂ ratio – величина различия (сглаживание add-0.5)\n\n'
            'Значимые различия (LL ≥ 3.84, p < 0.05) помечаются.'
        ),
                'comparison_help_title': 'Справка – Сравнительный анализ частот',
        'comparison_help_text': (
            '<h3>Сравнительный анализ частот</h3>'
            '<p>Раздел сопоставляет частоты слов в двух текстах и выявляет '
            'статистически значимые различия.</p>'

            '<h4>1. Log-likelihood (G²)</h4>'
            '<p>Основная метрика для сравнения корпусов. Показывает, насколько '
            'наблюдаемые частоты отклоняются от ожидаемых при гипотезе '
            '«слово одинаково частотно в обоих текстах». '
            'Пороги (df=1): G² ≥ 3.84 → p &lt; 0.05, ≥ 6.63 → p &lt; 0.01, '
            '≥ 10.83 → p &lt; 0.001.</p>'

            '<h4>2. χ² Пирсона</h4>'
            '<p>Классический критерий независимости признаков. Чувствителен '
            'к малым ожидаемым частотам.'
            'Используется как дополнительная проверка.</p>'

            '<h4>3. log₂ ratio</h4>'
            '<p>Величина различия в логарифмической шкале. '
            '<b>Положительное</b> значение означает, что слово чаще в первом '
            'тексте, <b>отрицательное</b> – во втором. '
            'Применяется сглаживание add-0.5, чтобы избежать деления на ноль.</p>'

            '<h4>4. Колонка «Статус»</h4>'
            '<p><b>«Только в 1» / «Только во 2»</b> – слово встречается только '
            'в одном тексте.<br>'
            '<b>«↑ в 1» / «↑ во 2»</b> – статистически значимое превышение '
            '(LL ≥ 3.84).<br>'
            '<b>«≈»</b> – различие статистически незначимо.</p>'
        ),
        'btn_comparison': 'Показать сравнение',
        'metrics_group': 'Лексическое разнообразие',
        'metrics_info': (
            'TTR – отношение кол-ва уникальных слов к общему кол-ву слов в тексте (зависит от длины текста)\n'
            'Herdan (ln V / ln N) и Guiraud (V / √N) – устраняют зависимость от длины текста\n'
            'Simpson diversity и Shannon entropy – чем выше показатели, тем разнообразнее лексика'
        ),
        'btn_metrics': 'Показать метрики',
        'contexts_source_group': 'Исходные тексты',
        'source_loaded': '✅ {} ({:,} симв.)',
        'source_not_loaded': 'Текст {} не загружен',
        'kwic_group': 'KWIC',
        'kwic_info': 'Вхождения слова с контекстом ±N слов.',
        'btn_kwic': 'Показать KWIC',
        'kwic_word': 'Слово:',
        'kwic_window': 'Окно (слов):',
        'kwic_source': 'Источник:',
        'kwic_search': 'Найти',
        'kwic_status_enter': 'Введите слово и нажмите «Найти»',
        'kwic_found': 'Найдено: {} вхождений',
        'kwic_word_required': 'Введите слово',
        'kwic_context_col': 'Контекст',
        'kwic_position_col': 'Позиция',
        'coll_group': 'Коллокации',
        'coll_info': 'Устойчивые словосочетания, отранжированные по PMI или t-score.',
        'btn_coll': 'Показать коллокации',
        'coll_n': 'n-грамма:',
        'coll_bigrams': 'Биграммы (n=2)',
        'coll_trigrams': 'Триграммы (n=3)',
        'coll_min_freq': 'Мин. частота:',
        'coll_metric': 'Метрика:',
        'coll_pmi': 'PMI',
        'coll_tscore': 't-score',
        'coll_freq': 'Частота',
        'coll_source': 'Источник:',
        'coll_calc': 'Рассчитать',
        'coll_status_configure': 'Настройте параметры и нажмите «Рассчитать»',
        'coll_found': 'Найдено: {} коллокаций',
        'coll_ngram_col': 'N-грамма',
        'coll_freq_col': 'Частота',
        'coll_score_col': 'Score',
        'btn_about': 'О программе',
        'error_title': 'Ошибка',
        'error_no_data': 'Сначала загрузите файл',
        'error_no_two': 'Для сравнения загрузите оба файла',
        'error_source_missing': 'Для KWIC/коллокаций загрузите .txt файл на вкладке «Обзор»',
        'error_empty_file': 'Файл пуст',
        'error_no_lemmas': 'Не удалось извлечь леммы',
        'error_missing_cols': 'Файл должен содержать столбцы: {}\nОтсутствуют: {}',
        'dialog_load_file': 'Выберите файл',
        'file_filter': 'Все поддерживаемые (*.txt *.xlsx);;Текстовые файлы (*.txt);;Excel файлы (*.xlsx)',
        'dialog_export': 'Сохранить в Excel',
        'export_which_file': 'Какой файл сохранить?',
        'export_done': 'Сохранено:\n{}',
        'success_title': 'Готово',
        'load_success': 'Файл {} успешно загружен!',
        'filter_significant': 'Только значимые (LL ≥ 3.84)',
        'search_placeholder': 'фильтр по слову',
        'shown_count': 'Показано: {} из {}',
        'comp_header_word': 'Слово',
        'comp_header_f1': 'F1',
        'comp_header_f2': 'F2',
        'comp_header_ll': 'LL',
        'comp_header_chi': 'χ²',
        'comp_header_lr': 'log₂ ratio',
        'comp_header_p': 'p-уровень',
        'comp_header_status': 'Статус',
        'status_only1': 'только в 1',
        'status_only2': 'только во 2',
        'status_up1': '↑ в 1',
        'status_up2': '↑ во 2',
        'status_approx': '≈',
        'export_btn': 'Экспорт в Excel',
        'close_btn': 'Закрыть',
        'metric_col': 'Метрика',
        'metric_N': 'Всего токенов (N)',
        'metric_V': 'Уникальных (V)',
        'metric_TTR': 'TTR = V / N',
        'metric_Herdan': 'Herdan = ln V / ln N',
        'metric_Guiraud': 'Guiraud = V / √N',
        'metric_Simpson': 'Simpson diversity (1−D)',
        'metric_Shannon': 'Shannon entropy (бит)',

        # ---- Справка по метрикам ----
        'help_btn': 'Справка',
        'metrics_help_title': 'Справка – Метрики лексического разнообразия',
        'metrics_help_text': (
            '<h3>Метрики лексического разнообразия</h3>'
            '<p>Показывают, насколько богат и разнообразен словарь текста. '
            'V – число уникальных слов, N – общее число слов (токенов).</p>'

            '<h4>1. TTR = V / N</h4>'
            '<p><b>Type-Token Ratio.</b> Доля уникальных слов среди всех токенов. '
            'Просто и наглядно, но <b>сильно зависит от длины текста</b>: '
            'чем длиннее текст, тем ниже TTR. '
            '<b>Нельзя сравнивать TTR текстов разной длины напрямую.</b></p>'

            '<h4>2. Herdan = ln V / ln N</h4>'
            '<p><b>Herdan\'s C.</b> Нормированная версия TTR. '
            'Устойчива к длине текста, поэтому подходит для сравнения '
            'текстов разного объёма.</p>'

            '<h4>3. Guiraud = V / √N</h4>'
            '<p><b>Guiraud\'s R.</b> Нормированная метрика. '
            'Альтернатива Herdan.</p>'

            '<h4>4. Simpson diversity (1 − D)</h4>'
            '<p>Вероятность того, что два случайно выбранных токена окажутся '
            '<b>разными</b> словами. Значения от 0 до 1; чем выше – тем разнообразнее.</p> '

            '<h4>5. Shannon entropy (бит)</h4>'
            '<p>Мера неопределённости распределения слов. Чем выше энтропия, '
            'тем труднее предсказать следующее слово и тем разнообразнее текст.</p>'

            '<h4>Почему так много метрик?</h4>'
            '<p>TTR чувствителен к длине, поэтому его одного недостаточно. '
            'Herdan и Guiraud дают нормированную оценку, '
            'Simpson и Shannon – вероятностную и информационную интерпретацию. '
            'Согласованные значения всех метрик усиливают вывод.</p>'
        ),
    },
    'en': {
        'window_title': 'LexAnalysis',
        'app_title': '─── LexAnalysis ───',
        'theme_light': '☀',
        'theme_dark': '🌙',
        'result_placeholder': 'Results will be displayed here',
        'lang_ru': 'RU',
        'lang_en': 'EN',
        'stats_group': 'Statistics',
        'stat_total': 'Total words {}: {}',
        'stat_unique': 'Unique words {}: {}',
        'stat_most_freq': 'Most frequent word {}: {}',
        'tab_overview': 'Overview',
        'tab_comparison': 'Comparison',
        'tab_metrics': 'Metrics',
        'tab_contexts': 'Contexts',
        'load_group': 'Load data',
        'radio_ancient': 'Manuscript',
        'radio_modern': 'Other',
        'btn_load_1': 'Load file 1',
        'btn_load_2': 'Load file 2',
        'btn_export_xlsx': 'Export to Excel',
        'file_not_loaded': 'File {} not loaded',
        'file_loaded_with_text': '✅ {} (text saved)',
        'file_loaded_no_text': '✅ {} (table only)',
        'file_error': 'Load error',
        'clouds_group': 'Word clouds',
        'choose_file': 'Choose file:',
        'file_1': 'File 1',
        'file_2': 'File 2',
        'cloud_all': 'All words',
        'cloud_unique': 'Unique words',
        'cloud_compare': 'Comparative cloud',
        'graphs_group': 'Charts',
        'graph_pie': 'Total words',
        'graph_bar': 'Unique and shared words',
        'graph_top': 'Top-10 frequent words',
        'graph_zipf': 'Rank and frequency comparison',
        'graph_hist': 'Frequency histogram',
        'graph_rank': 'Frequency difference',
        'comparison_group': 'Frequency comparison',
        'comparison_info': (
            'Comparisons of word frequencies in two files using:\n'
            '• Log-likelihood (G²) – significance of differences\n'
            '• Pearson χ² – independence of a words occurrence from its belonging to a text\n'
            '• log₂ ratio – magnitude of difference (add-0.5 smoothing)\n\n'
            'Significant differences (LL ≥ 3.84, p < 0.05) are marked.'
        ),
                'comparison_help_title': 'Help – Frequency comparison',
        'comparison_help_text': (
            '<h3>Frequency comparison</h3>'
            '<p>This section compares word frequencies in two texts and reveals '
            'statistically significant differences.</p>'

            '<h4>1. Log-likelihood (G²)</h4>'
            '<p>Primary metric for corpus comparison. Shows how much observed '
            'frequencies deviate from those expected under the hypothesis '
            '"the word is equally frequent in both texts". '
            'Thresholds (df=1): G² ≥ 3.84 → p &lt; 0.05, ≥ 6.63 → p &lt; 0.01, '
            '≥ 10.83 → p &lt; 0.001.</p>'

            '<h4>2. Pearson χ²</h4>'
            '<p>Classical test of independence.'
            'Sensitive to small expected frequencies.'
            'Used as a cross-check.</p>'

            '<h4>3. log₂ ratio</h4>'
            '<p>Effect size on a log scale. '
            '<b>Positive</b> value means the word is more frequent in the first '
            'text, <b>negative</b> – in the second. '
            'Add-0.5 smoothing is applied to avoid division by zero.</p>'

            '<h4>4. "Status" column</h4>'
            '<p><b>"Only in 1" / "Only in 2"</b> – the word occurs in only one '
            'text.<br>'
            '<b>"↑ in 1" / "↑ in 2"</b> – statistically significant excess '
            '(LL ≥ 3.84).<br>'
            '<b>"≈"</b> – difference is not significant.</p>'

        ),
        'btn_comparison': 'Show comparison',
        'metrics_group': 'Lexical diversity',
        'metrics_info': (
            'TTR – the ratio of the number of unique words to the total number of words in a text (depends on the length of the text)\n'
            'Herdan (ln V / ln N) and Guiraud (V / √N) – eliminate dependence on text length\n'
            'Simpson diversity and Shannon entropy – higher = more diverse.'
        ),
        'btn_metrics': 'Show metrics',
        'contexts_source_group': 'Source texts',
        'source_loaded': '✅ {} ({:,} chars)',
        'source_not_loaded': 'Text {} not loaded',
        'kwic_group': 'KWIC',
        'kwic_info': 'Word occurrences with ±N words of context.',
        'btn_kwic': 'Show KWIC',
        'kwic_word': 'Word:',
        'kwic_window': 'Window (words):',
        'kwic_source': 'Source:',
        'kwic_search': 'Search',
        'kwic_status_enter': 'Enter a word and click "Search"',
        'kwic_found': 'Found: {} occurrences',
        'kwic_word_required': 'Enter a word',
        'kwic_context_col': 'Context',
        'kwic_position_col': 'Position',
        'coll_group': 'Collocations',
        'coll_info': 'Stable word combinations ranked by PMI or t-score.',
        'btn_coll': 'Show collocations',
        'coll_n': 'n-gram:',
        'coll_bigrams': 'Bigrams (n=2)',
        'coll_trigrams': 'Trigrams (n=3)',
        'coll_min_freq': 'Min frequency:',
        'coll_metric': 'Metric:',
        'coll_pmi': 'PMI',
        'coll_tscore': 't-score',
        'coll_freq': 'Frequency',
        'coll_source': 'Source:',
        'coll_calc': 'Calculate',
        'coll_status_configure': 'Configure and click "Calculate"',
        'coll_found': 'Found: {} collocations',
        'coll_ngram_col': 'N-gram',
        'coll_freq_col': 'Frequency',
        'coll_score_col': 'Score',
        'btn_about': 'About',
        'error_title': 'Error',
        'error_no_data': 'Please load a file first',
        'error_no_two': 'Load both files for comparison',
        'error_source_missing': 'Load a .txt file on the Overview tab for this feature',
        'error_empty_file': 'File is empty',
        'error_no_lemmas': 'Could not extract lemmas',
        'error_missing_cols': 'File must contain columns: {}\nMissing: {}',
        'dialog_load_file': 'Choose a file',
        'file_filter': 'All supported (*.txt *.xlsx);;Text files (*.txt);;Excel files (*.xlsx)',
        'dialog_export': 'Save to Excel',
        'export_which_file': 'Which file to save?',
        'export_done': 'Saved:\n{}',
        'success_title': 'Done',
        'load_success': 'File {} loaded successfully!',
        'filter_significant': 'Significant only (LL ≥ 3.84)',
        'search_placeholder': 'filter by word',
        'shown_count': 'Shown: {} of {}',
        'comp_header_word': 'Word',
        'comp_header_f1': 'F1',
        'comp_header_f2': 'F2',
        'comp_header_ll': 'LL',
        'comp_header_chi': 'χ²',
        'comp_header_lr': 'log₂ ratio',
        'comp_header_p': 'p-level',
        'comp_header_status': 'Status',
        'status_only1': 'only in 1',
        'status_only2': 'only in 2',
        'status_up1': '↑ in 1',
        'status_up2': '↑ in 2',
        'status_approx': '≈',
        'export_btn': 'Export to Excel',
        'close_btn': 'Close',
        'metric_col': 'Metric',
        'metric_N': 'Total tokens (N)',
        'metric_V': 'Unique (V)',
        'metric_TTR': 'TTR = V / N',
        'metric_Herdan': 'Herdan = ln V / ln N',
        'metric_Guiraud': 'Guiraud = V / √N',
        'metric_Simpson': 'Simpson diversity (1−D)',
        'metric_Shannon': 'Shannon entropy (bits)',

        # ---- Metrics help ----
        'help_btn': 'Help',
        'metrics_help_title': 'Help – Lexical diversity metrics',
        'metrics_help_text': (
            '<h3>Lexical diversity metrics</h3>'
            '<p>Show how rich and diverse the vocabulary of a text is. '
            'V – number of unique words, N – total words (tokens).</p>'

            '<h4>1. TTR = V / N</h4>'
            '<p><b>Type-Token Ratio.</b> Share of unique words among all tokens. '
            'Simple and intuitive, but <b>strongly depends on text length</b>: '
            'longer texts have lower TTR. '
            '<b>Do not compare TTR across texts of different lengths.</b></p>'

            '<h4>2. Herdan = ln V / ln N</h4>'
            '<p><b>Herdan\'s C.</b> Normalized version of TTR. '
            'Stable across text lengths, suitable for comparing '
            'texts of different sizes.</p>'

            '<h4>3. Guiraud = V / √N</h4>'
            '<p><b>Guiraud\'s R.</b> Normalized metric. '
            'Alternative to Herdan.</p>'

            '<h4>4. Simpson diversity (1 − D)</h4>'
            '<p>Probability that two randomly chosen tokens are '
            '<b>different</b> words. Values from 0 to 1; higher = more diverse.</p> '

            '<h4>5. Shannon entropy (bits)</h4>'
            '<p>A measure of uncertainty in word distribution. '
            'Higher entropy = harder to predict the next word and more diverse text.</p>'

            '<h4>Why so many metrics?</h4>'
            '<p>TTR is length-sensitive, so it alone is not enough. '
            'Herdan and Guiraud give a normalized estimate, '
            'Simpson and Shannon – probabilistic and information-theoretic views. '
            'Agreement across all metrics strengthens the conclusion.</p>'
        ),
    },
}


THEMES = {
    'light': {
        'window_bg': '#FFF7E6', 'text': '#000000',
        'label_bg': '#FFFEFC', 'group_bg': '#FCFAF2',
        'input_bg': '#FFFFFF', 'input_text': '#000000',
        'table_bg': '#FFFFFF', 'table_alt_bg': '#F5F5F5', 'table_text': '#000000',
        'table_header_bg': '#2D3A47', 'table_header_text': '#FFFFFF',
        'tab_bg': '#F0F0F0', 'tab_selected_bg': '#2D3A47', 'tab_selected_text': '#FFFFFF',
        'divider': '#bdc3c7',
        'result_bg': '#f8f9fa', 'result_border': '#bdc3c7', 'result_text': '#7f8c8d',
        'border_blue': '#2D3A47', 'border_lightpink': '#F7C8D3', 'border_rosewood': '#B46A82',
        'border_green': '#A8B58A', 'border_teal': '#5bb9aa', 'border_lightblue': '#A9B7C6',
        'border_blue2': '#2D3A47', 'border_blue3': '#2D3A47', 'border_rosewood2': '#B46A82',
    },
    'dark': {
        'window_bg': '#1e1e1e', 'text': '#e0e0e0',
        'label_bg': '#2d2d2d', 'group_bg': '#252525',
        'input_bg': '#3c3c3c', 'input_text': '#e0e0e0',
        'table_bg': '#2d2d2d', 'table_alt_bg': '#383838', 'table_text': '#e0e0e0',
        'table_header_bg': '#2D3A47', 'table_header_text': '#FFFFFF',
        'tab_bg': '#2d2d2d', 'tab_selected_bg': '#4a9eff', 'tab_selected_text': '#FFFFFF',
        'divider': '#555555',
        'result_bg': '#2d2d2d', 'result_border': '#555555', 'result_text': '#999999',
        'border_blue': '#2D3A47', 'border_lightpink': '#F7C8D3', 'border_rosewood': '#B46A82',
        'border_green': '#A8B58A', 'border_teal': '#5bb9aa', 'border_lightblue': '#A9B7C6',
        'border_blue2': '#2D3A47', 'border_blue3': '#2D3A47', 'border_rosewood2': '#B46A82',
    },
}


# ---------- Палитра кнопок по рамкам ----------
BTN = {
    'load':        ('#A8B58A', '#96A478'),
    'cloud':       ('#F7C8D3', '#F0B0C1'),
    'graph':       ('#B46A82', '#9A5570'),
    'comparison':  ('#5bb9aa', '#4AAC9C'),
    'metrics':     ('#A9B7C6', '#8E9DAF'),
    'kwic':        ('#B46A82', '#9A5570'),
    'coll':        ('#2D3A47', '#3E5263'),
    'neutral':     ('#2D3A47', '#3E5263'),
    'close':       ('#e74c3c', '#c0392b'),
    'close2':      ('#7f8c8d', '#95a5a6'),
}


class WordCloudApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.df1 = None
        self.df2 = None
        self.source_text1 = None
        self.source_text2 = None
        self.loaded_path1 = None
        self.loaded_path2 = None
        self.is_ancient = True
        self.theme = 'light'
        self.lang = 'ru'
        self._scale = 1.0
        self._applied_scale = None

        self.morph = pymorphy3.MorphAnalyzer()

        self._load_fonts()
        self.setWindowTitle(self.tr_('window_title'))
        self.setMinimumSize(1400, 900)
        self._build_ui()
        self.set_style()
        # ВАЖНО: setExpanding после set_style – QSS может сбрасывать expanding
        if hasattr(self, 'tabs'):
            self.tabs.tabBar().setExpanding(True)
        self.on_text_type_changed()

    def _load_fonts(self):
        self.font_ui = "Libron"
        for name in ("Libron-Regular.otf", "Libron-Bold.otf", "Libron-Italic.otf"):
            path = resource_path(name)
            if os.path.exists(path):
                fid = QFontDatabase.addApplicationFont(path)
                if fid >= 0:
                    families = QFontDatabase.applicationFontFamilies(fid)
                    if families and name.startswith("Libron-Regular"):
                        self.font_ui = families[0]
        menaion = resource_path('menaionunicode.otf')
        self.menaion_path = menaion if os.path.exists(menaion) else None

    def tr_(self, key):
        return I18N.get(self.lang, I18N['ru']).get(key, key)
    
    def _style_btn(self, btn, kind, scale=None):
        if scale is None:
            scale = self._scale
        bg, hover = BTN.get(kind, BTN['neutral'])
        btn.setProperty('btn_kind', kind)   # чтобы _apply_scale знал тип
        text_color = _contrast_text(bg)
        pad = max(3, int(round(8 * scale)))
        radius = max(3, int(round(8 * scale)))
        fsz = max(9, int(round(14 * scale)))
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {bg};
                color: {text_color};
                border-radius: {radius}px;
                padding: {pad}px;
                font-size: {fsz}px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {hover};
            }}
        """)

    def _strip_whats_this(self, dialog):
        """Убирает нерабочий '?' (What's This) из заголовка диалога."""
        dialog.setWindowFlags(
            dialog.windowFlags() & ~Qt.WindowContextHelpButtonHint
        )

    def _current_scale(self):
        if self.isMaximized() or self.isFullScreen():
            screen = self.screen() or QApplication.primaryScreen()
            if screen is not None:
                sz = screen.size()
                return min(sz.width() / REF_W, sz.height() / REF_H)
        return min(self.width() / REF_W, self.height() / REF_H)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        s = self._current_scale()
        if self._applied_scale is None or abs(s - self._applied_scale) > 0.05:
            self._applied_scale = s
            self._apply_scale(s)

    def _apply_scale(self, s):
        self._scale = s
        self.set_style()
        if hasattr(self, 'title_label'):
            self.title_label.setFont(QFont(self.font_ui, max(8, int(round(26 * s))), QFont.Bold))
        for gb in self.findChildren(QGroupBox):
            f = gb.font()
            f.setPointSizeF(max(6.0, 12.0 * s))
            f.setBold(True)
            gb.setFont(f)
        for lbl in self.findChildren(QLabel):
            if lbl is getattr(self, 'title_label', None):
                continue
            if lbl is getattr(self, 'result_label', None):
                continue
            if isinstance(lbl, ScalableImageLabel):
                continue
            f = lbl.font()
            f.setPointSizeF(max(6.0, 10.0 * s))
            lbl.setFont(f)
        for w in self.findChildren(QRadioButton) + self.findChildren(QCheckBox):
            f = w.font()
            f.setPointSizeF(max(6.0, 10.0 * s))
            w.setFont(f)
        for btn in self.findChildren(QPushButton):
            kind = btn.property('btn_kind')
            if kind:
                self._style_btn(btn, kind, s)
            else:
                f = btn.font()
                f.setPointSizeF(max(6.0, 10.0 * s))
                btn.setFont(f)
        if hasattr(self, 'result_label'):
            T = THEMES[self.theme]
            self.result_label.setStyleSheet(f"""
                QLabel {{
                    background-color: {T['result_bg']};
                    border: 2px dashed {T['result_border']};
                    border-radius: {max(6, int(round(10 * s)))}px;
                    padding: {max(8, int(round(20 * s)))}px;
                    font-size: {max(10, int(round(20 * s)))}px;
                    color: {T['result_text']};
                }}
            """)

    def _group_style(self, color_key, font_size=12):
        T = THEMES[self.theme]
        color = T.get(color_key, '#3498db')
        return f"""
            QGroupBox {{
                font-weight: bold;
                border: 2px solid {color};
                border-radius: 10px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: {T['group_bg']};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                padding: 0 5px 0 5px;
                font-size: {font_size}pt;
            }}
        """

    def _build_ui(self):
        bg = THEMES[self.theme]['window_bg']
        central = QWidget()
        central.setStyleSheet(f"background-color: {bg};")
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        title_layout = QHBoxLayout()
        title_layout.setAlignment(Qt.AlignCenter)
        self.title_label = QLabel(self.tr_('app_title'))
        self.title_label.setFont(QFont(self.font_ui, 26, QFont.Bold))
        title_layout.addWidget(self.title_label)
        main_layout.addLayout(title_layout)

        switchers = QHBoxLayout()
        switchers.setAlignment(Qt.AlignCenter)
        self.radio_theme_light = QRadioButton(self.tr_('theme_light'))
        self.radio_theme_dark = QRadioButton(self.tr_('theme_dark'))
        self.radio_theme_light.setChecked(self.theme == 'light')
        self.radio_theme_dark.setChecked(self.theme == 'dark')
        self.radio_theme_light.toggled.connect(lambda c: c and self._change_theme('light'))
        self.radio_theme_dark.toggled.connect(lambda c: c and self._change_theme('dark'))
        switchers.addWidget(self.radio_theme_light)
        switchers.addWidget(self.radio_theme_dark)
        switchers.addWidget(QLabel("   |   "))
        self.radio_lang_ru = QRadioButton(self.tr_('lang_ru'))
        self.radio_lang_en = QRadioButton(self.tr_('lang_en'))
        self.radio_lang_ru.setChecked(self.lang == 'ru')
        self.radio_lang_en.setChecked(self.lang == 'en')
        self.radio_lang_ru.toggled.connect(lambda c: c and self._change_language('ru'))
        self.radio_lang_en.toggled.connect(lambda c: c and self._change_language('en'))
        switchers.addWidget(self.radio_lang_ru)
        switchers.addWidget(self.radio_lang_en)
        main_layout.addLayout(switchers)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        main_layout.addWidget(line)

        main_layout.addWidget(self._build_stats_group())

        content_layout = QHBoxLayout()
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tab_overview(), self.tr_('tab_overview'))
        self.tabs.addTab(self._build_tab_comparison(), self.tr_('tab_comparison'))
        self.tabs.addTab(self._build_tab_metrics(), self.tr_('tab_metrics'))
        self.tabs.addTab(self._build_tab_contexts(), self.tr_('tab_contexts'))
        # Дополнительно: qproperty-expanding в QSS (см. set_style)
        self.tabs.tabBar().setExpanding(True)
        self.tabs.tabBar().setDrawBase(False)
        content_layout.addWidget(self.tabs, 1)

        right_panel = QWidget()
        right_panel.setStyleSheet(f"background-color: {THEMES[self.theme]['window_bg']};")
        right_layout = QVBoxLayout(right_panel)

        image_label = ScalableImageLabel()
        pixmap = QPixmap(resource_path("kirill_and_mephodius.jpg"))
        if not pixmap.isNull():
            image_label.set_original(pixmap)
            right_layout.addWidget(image_label, 6)
            
        self.result_label = QLabel(self.tr_('result_placeholder'))
        self.result_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.result_label, 1)
        content_layout.addWidget(right_panel, 2)
        main_layout.addLayout(content_layout)

    def _build_stats_group(self):
        group = QGroupBox(self.tr_('stats_group'))
        group.setFont(QFont(self.font_ui, 12, QFont.Bold))
        group.setStyleSheet(self._group_style('border_blue'))
        layout = QGridLayout()
        self.total_words_label1 = QLabel(self.tr_('stat_total').format(1, '—'))
        self.unique_words_label1 = QLabel(self.tr_('stat_unique').format(1, '—'))
        self.most_freq_label1 = QLabel(self.tr_('stat_most_freq').format(1, '—'))
        self.total_words_label2 = QLabel(self.tr_('stat_total').format(2, '—'))
        self.unique_words_label2 = QLabel(self.tr_('stat_unique').format(2, '—'))
        self.most_freq_label2 = QLabel(self.tr_('stat_most_freq').format(2, '—'))
        for label in (self.total_words_label1, self.unique_words_label1,
                      self.most_freq_label1, self.total_words_label2,
                      self.unique_words_label2, self.most_freq_label2):
            label.setFont(QFont(self.font_ui, 10))
            label.setStyleSheet(
                f"padding: 5px; background-color: {THEMES[self.theme]['label_bg']};"
                f" border-radius: 5px;")
        layout.addWidget(self.total_words_label1, 0, 0)
        layout.addWidget(self.unique_words_label1, 0, 1)
        layout.addWidget(self.most_freq_label1, 0, 2)
        layout.addWidget(self.total_words_label2, 1, 0)
        layout.addWidget(self.unique_words_label2, 1, 1)
        layout.addWidget(self.most_freq_label2, 1, 2)
        group.setLayout(layout)
        return group

    def _make_scroll_tab(self):
        bg = THEMES[self.theme]['window_bg']
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background-color: {bg}; border: none; }}")
        content = QWidget()
        content.setStyleSheet(f"background-color: {bg};")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        scroll.setWidget(content)
        scroll.viewport().setStyleSheet(f"background-color: {bg};")
        return scroll, layout

    def _build_tab_overview(self):
        scroll, layout = self._make_scroll_tab()

        g = QGroupBox(self.tr_('load_group'))
        g.setFont(QFont(self.font_ui, 12, QFont.Bold))
        g.setStyleSheet(self._group_style('border_green'))
        v = QVBoxLayout()

        type_group = QWidget()
        type_group.setStyleSheet("background: transparent;")
        type_layout = QHBoxLayout(type_group)
        self.radio_ancient = QRadioButton(self.tr_('radio_ancient'))
        self.radio_modern = QRadioButton(self.tr_('radio_modern'))
        self.radio_ancient.setFont(QFont(self.font_ui, 10))
        self.radio_modern.setFont(QFont(self.font_ui, 10))
        self.radio_ancient.setChecked(True)
        self.radio_ancient.toggled.connect(self.on_text_type_changed)
        type_layout.addWidget(self.radio_ancient)
        type_layout.addWidget(self.radio_modern)
        v.addWidget(type_group)

        self.load_btn1 = QPushButton(self.tr_('btn_load_1'))
        self.load_btn1.clicked.connect(lambda: self.load_file(1))
        self._style_btn(self.load_btn1, 'load')
        v.addWidget(self.load_btn1)
        self.file_label1 = QLabel(self.tr_('file_not_loaded').format(1))
        self.file_label1.setStyleSheet("color: #e74c3c; padding: 1px; font-style: italic;")
        v.addWidget(self.file_label1)

        self.load_btn2 = QPushButton(self.tr_('btn_load_2'))
        self.load_btn2.clicked.connect(lambda: self.load_file(2))
        self._style_btn(self.load_btn2, 'load')
        v.addWidget(self.load_btn2)
        self.file_label2 = QLabel(self.tr_('file_not_loaded').format(2))
        self.file_label2.setStyleSheet("color: #e74c3c; padding: 1px; font-style: italic;")
        v.addWidget(self.file_label2)

        self.export_btn = QPushButton(self.tr_('btn_export_xlsx'))
        self.export_btn.clicked.connect(self.export_to_excel)
        self._style_btn(self.export_btn, 'load')
        v.addWidget(self.export_btn)

        g.setLayout(v)
        layout.addWidget(g)

        g = QGroupBox(self.tr_('clouds_group'))
        g.setFont(QFont(self.font_ui, 12, QFont.Bold))
        g.setStyleSheet(self._group_style('border_lightpink'))
        v = QVBoxLayout()
        row = QHBoxLayout()
        choose_label = QLabel(self.tr_('choose_file'))
        # Шрифт как у кнопок
        choose_label.setFont(QFont(self.font_ui, 10))
        row.addWidget(choose_label)
        self.cloud_file_radio1 = QRadioButton(self.tr_('file_1'))
        self.cloud_file_radio2 = QRadioButton(self.tr_('file_2'))
        # Шрифт как у кнопок
        self.cloud_file_radio1.setFont(QFont(self.font_ui, 10))
        self.cloud_file_radio2.setFont(QFont(self.font_ui, 10))
        self.cloud_file_radio1.setChecked(True)
        row.addWidget(self.cloud_file_radio1)
        row.addWidget(self.cloud_file_radio2)
        row.addStretch()
        v.addLayout(row)
        for text, handler in [
            (self.tr_('cloud_all'), lambda: self.show_cloud_for_selected('all')),
            (self.tr_('cloud_unique'), lambda: self.show_cloud_for_selected('unique')),
            (self.tr_('cloud_compare'), self.show_comparison_clouds),
        ]:
            btn = QPushButton(text)
            btn.clicked.connect(handler)
            self._style_btn(btn, 'cloud')
            v.addWidget(btn)
        g.setLayout(v)
        layout.addWidget(g)

        g = QGroupBox(self.tr_('graphs_group'))
        g.setFont(QFont(self.font_ui, 12, QFont.Bold))
        g.setStyleSheet(self._group_style('border_rosewood'))
        v = QVBoxLayout()
        for text, handler in [
            (self.tr_('graph_pie'), self.show_pie_chart),
            (self.tr_('graph_bar'), self.show_bar_chart),
            (self.tr_('graph_top'), self.show_top_words_chart_dialog),
            (self.tr_('graph_rank'), self.show_diff_chart),
            (self.tr_('graph_hist'), self.show_histogram),
            (self.tr_('graph_zipf'), self.show_scatter_plot),
        ]:
            btn = QPushButton(text)
            btn.clicked.connect(handler)
            self._style_btn(btn, 'graph')
            v.addWidget(btn)
        g.setLayout(v)
        layout.addWidget(g)

        layout.addStretch()
        info_btn = QPushButton(self.tr_('btn_about'))
        info_btn.clicked.connect(self.show_info)
        self._style_btn(info_btn, 'neutral')
        layout.addWidget(info_btn)
        return scroll

    def _build_tab_comparison(self):
        scroll, layout = self._make_scroll_tab()
        g = QGroupBox(self.tr_('comparison_group'))
        g.setFont(QFont(self.font_ui, 12, QFont.Bold))
        g.setStyleSheet(self._group_style('border_teal'))
        v = QVBoxLayout()
        info = QLabel(self.tr_('comparison_info'))
        info.setWordWrap(True)
        info.setFont(QFont(self.font_ui, 10))
        v.addWidget(info)
        btn = QPushButton(self.tr_('btn_comparison'))
        btn.clicked.connect(self.show_comparison_table)
        self._style_btn(btn, 'comparison')
        v.addWidget(btn)
        g.setLayout(v)
        layout.addWidget(g)
        layout.addStretch()
        return scroll

    def _build_tab_metrics(self):
        scroll, layout = self._make_scroll_tab()
        g = QGroupBox(self.tr_('metrics_group'))
        g.setFont(QFont(self.font_ui, 12, QFont.Bold))
        g.setStyleSheet(self._group_style('border_lightblue'))
        v = QVBoxLayout()
        info = QLabel(self.tr_('metrics_info'))
        info.setWordWrap(True)
        # Шрифт как у кнопок
        info.setFont(QFont(self.font_ui, 10))
        v.addWidget(info)
        btn = QPushButton(self.tr_('btn_metrics'))
        btn.clicked.connect(self.show_metrics_dialog)
        self._style_btn(btn, 'metrics')
        v.addWidget(btn)
        g.setLayout(v)
        layout.addWidget(g)
        layout.addStretch()
        return scroll

    def _build_tab_contexts(self):
        scroll, layout = self._make_scroll_tab()

        g = QGroupBox(self.tr_('contexts_source_group'))
        g.setFont(QFont(self.font_ui, 12, QFont.Bold))
        g.setStyleSheet(self._group_style('border_blue2'))
        v = QVBoxLayout()
        self.source_label1 = QLabel(self.tr_('source_not_loaded').format(1))
        # Шрифт как у кнопок
        self.source_label1.setFont(QFont(self.font_ui, 10))
        self.source_label1.setStyleSheet("color: #e74c3c; padding: 1px; font-style: italic;")
        v.addWidget(self.source_label1)
        self.source_label2 = QLabel(self.tr_('source_not_loaded').format(2))
        self.source_label2.setFont(QFont(self.font_ui, 10))
        self.source_label2.setStyleSheet("color: #e74c3c; padding: 1px; font-style: italic;")
        v.addWidget(self.source_label2)
        hint = QLabel("ℹ️ " + self.tr_('error_source_missing'))
        hint.setWordWrap(True)
        hint.setFont(QFont(self.font_ui, 10))
        hint.setStyleSheet("color: #7f8c8d; font-style: italic; padding: 4px;")
        v.addWidget(hint)
        g.setLayout(v)
        layout.addWidget(g)

        g = QGroupBox(self.tr_('kwic_group'))
        g.setFont(QFont(self.font_ui, 12, QFont.Bold))
        g.setStyleSheet(self._group_style('border_rosewood2'))
        v = QVBoxLayout()
        info = QLabel(self.tr_('kwic_info'))
        info.setWordWrap(True)
        info.setFont(QFont(self.font_ui, 10))
        v.addWidget(info)
        btn = QPushButton(self.tr_('btn_kwic'))
        btn.clicked.connect(self.show_kwic_dialog)
        self._style_btn(btn, 'kwic')
        v.addWidget(btn)
        g.setLayout(v)
        layout.addWidget(g)

        g = QGroupBox(self.tr_('coll_group'))
        g.setFont(QFont(self.font_ui, 12, QFont.Bold))
        g.setStyleSheet(self._group_style('border_blue3'))
        v = QVBoxLayout()
        info = QLabel(self.tr_('coll_info'))
        info.setWordWrap(True)
        info.setFont(QFont(self.font_ui, 10))
        v.addWidget(info)
        btn = QPushButton(self.tr_('btn_coll'))
        btn.clicked.connect(self.show_collocations_dialog)
        self._style_btn(btn, 'coll')
        v.addWidget(btn)
        g.setLayout(v)
        layout.addWidget(g)

        layout.addStretch()
        return scroll

    def set_style(self):
        s = getattr(self, '_scale', 1.0)
        tab_fs    = max(9,  int(round(13 * s)))
        tab_pv    = max(4,  int(round(8  * s)))
        tab_ph    = max(6,  int(round(12 * s)))
        tab_minw  = max(60, int(round(100 * s)))
        T = THEMES[self.theme]
        f = self.font_ui
        self.setStyleSheet(f"""
            QMainWindow {{ background-color: {T['window_bg']}; }}
            QWidget {{ color: {T['text']}; }}
            QGroupBox {{ font-family: '{f}', Libron, sans-serif;
                         color: {T['text']}; }}
            QLabel {{ font-family: '{f}', Libron, sans-serif;
                      color: {T['text']}; }}
            QPushButton {{ font-family: '{f}', Libron, sans-serif; }}
            QDialogButtonBox QPushButton {{
                background-color: {T['input_bg']};
                color: {T['input_text']};
                border: 1px solid {T['divider']};
                border-radius: 6px;
                padding: 6px 16px;
                min-width: 80px;
                font-weight: bold; }}
            QDialogButtonBox QPushButton:hover {{
                background-color: {T['tab_selected_bg']};
                color: {T['tab_selected_text']}; }}
            QDialogButtonBox QPushButton:pressed {{
                background-color: {T['tab_selected_bg']};
                color: {T['tab_selected_text']}; }}
            QRadioButton {{ font-family: '{f}', Libron, sans-serif;
                            color: {T['text']}; }}
            QCheckBox {{ color: {T['text']};
                         font-family: '{f}', Libron, sans-serif; }}
            QLineEdit {{ background-color: {T['input_bg']};
                         color: {T['input_text']};
                         border: 1px solid {T['divider']};
                         border-radius: 4px; padding: 4px; }}
            QSpinBox {{ background-color: {T['input_bg']};
                        color: {T['input_text']};
                        border: 1px solid {T['divider']};
                        border-radius: 4px; padding: 2px; }}
            QComboBox {{ background-color: {T['input_bg']};
                         color: {T['input_text']};
                         border: 1px solid {T['divider']};
                         border-radius: 4px; padding: 2px; }}
            QComboBox QAbstractItemView {{ background-color: {T['input_bg']};
                                           color: {T['input_text']};
                                           selection-background-color: {T['tab_selected_bg']}; }}
            QTableWidget {{ background-color: {T['table_bg']};
                            alternate-background-color: {T['table_alt_bg']};
                            color: {T['table_text']};
                            gridline-color: {T['divider']}; }}
            QHeaderView::section {{ background-color: {T['table_header_bg']};
                                    color: {T['table_header_text']};
                                    padding: 4px; border: none;
                                    font-family: '{f}', Libron, sans-serif; }}
            QTabWidget::pane {{
                background-color: {T['window_bg']};
                border: 1px solid {T['divider']};
            }}
            QTabWidget > QWidget {{
                background-color: {T['window_bg']};
            }}
            QScrollArea > QWidget > QWidget {{
                background-color: {T['window_bg']};
            }}
            QTabBar {{
                qproperty-expanding: true;
                qproperty-drawBase: false;
            }}
            QTabBar::tab {{
                background-color: {T['tab_bg']};
                color: {T['text']};
                padding: {tab_pv}px {tab_ph}px;
                font-weight: bold;
                font-size: {tab_fs}px;
                font-family: '{f}', Libron, sans-serif;
                min-width: {tab_minw}px;
            }}
            QTabBar::tab:selected {{ background-color: {T['tab_selected_bg']};
                                     color: {T['tab_selected_text']}; }}
            QScrollArea {{ background-color: {T['window_bg']}; border: none; }}
            QDialog {{ background-color: {T['window_bg']}; }}
        """)
        # ВАЖНО: применяем expanding ещё раз после установки QSS —
        # т.к. setStyleSheet может сбрасывать expanding у QTabBar
        if hasattr(self, 'tabs'):
            self.tabs.tabBar().setExpanding(True)

    def _change_theme(self, theme):
        if theme == self.theme:
            return
        self.theme = theme
        self._rebuild_ui()

    def _change_language(self, lang):
        if lang == self.lang:
            return
        self.lang = lang
        self.setWindowTitle(self.tr_('window_title'))
        self._rebuild_ui()

    def _rebuild_ui(self):
        current_tab = self.tabs.currentIndex() if hasattr(self, 'tabs') else 0
        old = self.centralWidget()
        if old is not None:
            old.setParent(None)
            old.deleteLater()
        self._build_ui()
        if hasattr(self, 'tabs'):
            self.tabs.tabBar().setExpanding(True)
        self._refresh_labels()
        if hasattr(self, 'tabs'):
            self.tabs.setCurrentIndex(min(current_tab, self.tabs.count() - 1))
        self._apply_scale(self._scale)

    def _refresh_labels(self):
        for num in (1, 2):
            df = self.df1 if num == 1 else self.df2
            if df is None:
                continue
            self._update_stats_labels(df, num)
            path = self.loaded_path1 if num == 1 else self.loaded_path2
            source = self.source_text1 if num == 1 else self.source_text2
            name = os.path.basename(path) if path else '—'
            label = self.file_label1 if num == 1 else self.file_label2
            if source is not None:
                text = self.tr_('file_loaded_with_text').format(name)
            else:
                text = self.tr_('file_loaded_no_text').format(name)
            label.setText(text)
            label.setStyleSheet("color: #27ae60; padding: 1px; font-style: normal;")
        if hasattr(self, 'source_label1') and self.source_text1 is not None:
            self.source_label1.setText(
                self.tr_('source_loaded').format(
                    os.path.basename(self.loaded_path1 or '—'),
                    len(self.source_text1)))
            self.source_label1.setStyleSheet(
                "color: #27ae60; padding: 1px; font-style: normal;")
        if hasattr(self, 'source_label2') and self.source_text2 is not None:
            self.source_label2.setText(
                self.tr_('source_loaded').format(
                    os.path.basename(self.loaded_path2 or '—'),
                    len(self.source_text2)))
            self.source_label2.setStyleSheet(
                "color: #27ae60; padding: 1px; font-style: normal;")

    def on_text_type_changed(self):
        self.is_ancient = self.radio_ancient.isChecked()

    def _read_text_file(self, path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            try:
                with open(path, 'r', encoding='cp1251') as f:
                    return f.read()
            except Exception as e:
                QMessageBox.critical(self, self.tr_('error_title'), str(e))
                return None

    def load_file(self, file_num):
        file_path, _ = QFileDialog.getOpenFileName(
            self, self.tr_('dialog_load_file'), "", self.tr_('file_filter'))
        if not file_path:
            return
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == '.txt':
                text = self._read_text_file(file_path)
                if text is None:
                    return
                if not text.strip():
                    QMessageBox.warning(self, self.tr_('error_title'),
                                        self.tr_('error_empty_file'))
                    return
                lemmas = self.lemmatize_russian(text)
                if not lemmas:
                    QMessageBox.warning(self, self.tr_('error_title'),
                                        self.tr_('error_no_lemmas'))
                    return
                freq = Counter(lemmas)
                items = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
                df = pd.DataFrame(items, columns=["N-грамма", "F"])
                df.insert(0, "Ранг", range(1, len(df) + 1))
                source = text
            else:
                df = pd.read_excel(file_path)
                required = ['N-грамма', 'F', 'Ранг']
                missing = [c for c in required if c not in df.columns]
                if missing:
                    QMessageBox.warning(
                        self, self.tr_('error_title'),
                        self.tr_('error_missing_cols').format(
                            ', '.join(required), ', '.join(missing)))
                    return
                df = df.dropna(how='all').dropna(subset=['N-грамма'])
                df['N-грамма'] = df['N-грамма'].str.lower()
                df['F'] = pd.to_numeric(df['F'], errors='coerce').fillna(0).astype(int)
                df = df[df['F'] > 0]
                source = None

            if file_num == 1:
                self.df1 = df
                self.source_text1 = source
                self.loaded_path1 = file_path
                self._update_stats_labels(df, 1)
                name = os.path.basename(file_path)
                text = (self.tr_('file_loaded_with_text').format(name)
                        if source is not None
                        else self.tr_('file_loaded_no_text').format(name))
                self.file_label1.setText(text)
                self.file_label1.setStyleSheet(
                    "color: #27ae60; padding: 1px; font-style: normal;")
                if source is not None and hasattr(self, 'source_label1'):
                    self.source_label1.setText(
                        self.tr_('source_loaded').format(name, len(source)))
                    self.source_label1.setStyleSheet(
                        "color: #27ae60; padding: 1px; font-style: normal;")
            else:
                self.df2 = df
                self.source_text2 = source
                self.loaded_path2 = file_path
                self._update_stats_labels(df, 2)
                name = os.path.basename(file_path)
                text = (self.tr_('file_loaded_with_text').format(name)
                        if source is not None
                        else self.tr_('file_loaded_no_text').format(name))
                self.file_label2.setText(text)
                self.file_label2.setStyleSheet(
                    "color: #27ae60; padding: 1px; font-style: normal;")
                if source is not None and hasattr(self, 'source_label2'):
                    self.source_label2.setText(
                        self.tr_('source_loaded').format(name, len(source)))
                    self.source_label2.setStyleSheet(
                        "color: #27ae60; padding: 1px; font-style: normal;")

            QMessageBox.information(
                self, self.tr_('success_title'),
                self.tr_('load_success').format(file_num))
        except Exception as e:
            QMessageBox.critical(self, self.tr_('error_title'), str(e))
            if file_num == 1:
                self.df1 = None
                self.file_label1.setText(self.tr_('file_error'))
            else:
                self.df2 = None
                self.file_label2.setText(self.tr_('file_error'))

    def _update_stats_labels(self, df, num):
        total = int(df['F'].sum())
        unique = df['N-грамма'].nunique()
        most = df.loc[df['F'].idxmax(), 'N-грамма'] if not df.empty else "—"
        if num == 1:
            self.total_words_label1.setText(self.tr_('stat_total').format(1, total))
            self.unique_words_label1.setText(self.tr_('stat_unique').format(1, unique))
            self.most_freq_label1.setText(self.tr_('stat_most_freq').format(1, most))
        else:
            self.total_words_label2.setText(self.tr_('stat_total').format(2, total))
            self.unique_words_label2.setText(self.tr_('stat_unique').format(2, unique))
            self.most_freq_label2.setText(self.tr_('stat_most_freq').format(2, most))

    def export_to_excel(self):
        if self.df1 is None and self.df2 is None:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_data'))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr_('dialog_export'))
        self._strip_whats_this(dialog)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(self.tr_('export_which_file')))
        rb1 = QRadioButton(self.tr_('file_1'))
        rb2 = QRadioButton(self.tr_('file_2'))
        if self.df1 is None:
            rb1.setEnabled(False); rb2.setChecked(True)
        elif self.df2 is None:
            rb2.setEnabled(False); rb1.setChecked(True)
        else:
            rb1.setChecked(True)
        layout.addWidget(rb1)
        layout.addWidget(rb2)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dialog.accept)
        bb.rejected.connect(dialog.reject)
        layout.addWidget(bb)
        if dialog.exec_() != QDialog.Accepted:
            return
        df = self.df1 if rb1.isChecked() else self.df2
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr_('dialog_export'), "", "Excel (*.xlsx)")
        if not path:
            return
        try:
            df.to_excel(path, index=False)
            QMessageBox.information(self, self.tr_('success_title'),
                                    self.tr_('export_done').format(path))
        except Exception as e:
            QMessageBox.critical(self, self.tr_('error_title'), str(e))

    def lemmatize_russian(self, text):
        words = re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", text, re.UNICODE)
        lemmas = []
        for word in words:
            try:
                parsed = self.morph.parse(word.lower())[0]
                if parsed.normal_form:
                    lemmas.append(parsed.normal_form)
            except Exception:
                continue
        return lemmas

    def get_freq_dict(self, df):
        if df is None:
            return {}
        return {str(r['N-грамма']): int(r['F']) for _, r in df.iterrows()}

    def show_cloud(self, freq_dict, title, colormap):
        if not freq_dict:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_data'))
            return
        win = QMainWindow(self)
        win.setWindowTitle(title)
        win.setMinimumSize(800, 600)
        widget = QWidget()
        win.setCentralWidget(widget)
        layout = QVBoxLayout(widget)
        fig = Figure(figsize=(12, 10))
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)
        wc_font = self.menaion_path if self.is_ancient else None
        wordcloud = WordCloud(
            width=800, height=600, background_color='white',
            colormap=colormap, max_words=100, relative_scaling=0.5,
            font_path=wc_font, normalize_plurals=False,
        ).generate_from_frequencies(freq_dict)
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=16, fontweight='bold')
        canvas.draw()
        layout.addWidget(canvas)
        close_btn = QPushButton(self.tr_('close_btn'))
        close_btn.clicked.connect(win.close)
        self._style_btn(close_btn, 'close')
        layout.addWidget(close_btn)
        win.show()

    def show_cloud_for_selected(self, cloud_type):
        file_num = 1 if self.cloud_file_radio1.isChecked() else 2
        df = self.df1 if file_num == 1 else self.df2
        if df is None:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_data'))
            return
        freq = self.get_freq_dict(df)
        label = self.tr_('file_1') if file_num == 1 else self.tr_('file_2')
        title = f"{label} — {'all' if cloud_type == 'all' else 'unique'}"
        cmap = 'viridis' if cloud_type == 'all' else 'plasma'
        self.show_cloud(freq, title, cmap)

    def show_comparison_clouds(self):
        if self.df1 is None or self.df2 is None:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_two'))
            return
        freq1 = self.get_freq_dict(self.df1)
        freq2 = self.get_freq_dict(self.df2)
        win = QMainWindow(self)
        win.setWindowTitle(self.tr_('cloud_compare'))
        win.setMinimumSize(1600, 800)
        widget = QWidget()
        win.setCentralWidget(widget)
        layout = QVBoxLayout(widget)
        fig = Figure(figsize=(16, 10))
        canvas = FigureCanvas(fig)
        wc_font = self.menaion_path if self.is_ancient else None
        for idx, (freq, title, cmap) in enumerate(
                [(freq1, self.tr_('file_1'), 'viridis'),
                 (freq2, self.tr_('file_2'), 'plasma')], start=1):
            ax = fig.add_subplot(1, 2, idx)
            wc = WordCloud(
                width=800, height=600, background_color='white',
                colormap=cmap, max_words=100, relative_scaling=0.5,
                font_path=wc_font, normalize_plurals=False,
            ).generate_from_frequencies(freq)
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            ax.set_title(title, fontsize=16, fontweight='bold')
        fig.suptitle(self.tr_('cloud_compare'), fontsize=20, fontweight='bold')
        fig.tight_layout()
        canvas.draw()
        layout.addWidget(canvas)
        close_btn = QPushButton(self.tr_('close_btn'))
        close_btn.clicked.connect(win.close)
        self._style_btn(close_btn, 'close')
        layout.addWidget(close_btn)
        win.show()

    def create_figure(self, plot_func, use_df=None):
        df_to_use = use_df if use_df is not None else self.df1
        if df_to_use is None:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_data'))
            return
        win = QMainWindow(self)
        win.setMinimumSize(800, 600)
        widget = QWidget()
        win.setCentralWidget(widget)
        layout = QVBoxLayout(widget)
        fig = Figure(figsize=(10, 8))
        canvas = FigureCanvas(fig)
        plot_func(fig, df_to_use)
        canvas.draw()
        layout.addWidget(canvas)
        close_btn = QPushButton(self.tr_('close_btn'))
        close_btn.clicked.connect(win.close)
        self._style_btn(close_btn, 'close')
        layout.addWidget(close_btn)
        win.show()

    def show_pie_chart(self):
        def plot_pie(fig, df):
            ax = fig.add_subplot(111)
            # ИСПРАВЛЕНО: всего токенов = сумма частот, а не число строк
            total = int(df['F'].sum())
            unique = df['N-грамма'].nunique()
            non_unique = total - unique
            ax.pie([unique, non_unique],
                   labels=[f'Unique\n({unique})', f'Repeated\n({non_unique})'],
                   colors=['#A8B58A', '#B46A82'],
                   autopct='%1.1f%%', startangle=90)
            ax.set_title(self.tr_('graph_pie'), fontsize=14, fontweight='bold')
        self.create_figure(plot_pie)

    def show_bar_chart(self):
        if self.df1 is None or self.df2 is None:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_two'))
            return
        win = QMainWindow(self)
        win.setMinimumSize(800, 600)
        widget = QWidget()
        win.setCentralWidget(widget)
        layout = QVBoxLayout(widget)
        fig = Figure(figsize=(10, 8))
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)
        data = [
            (f'{self.tr_("stat_total").split(":")[0]}\n{self.tr_("file_1")}',
             int(self.df1['F'].sum()), '#2D3A47'),
            (f'{self.tr_("stat_unique").split(":")[0]}\n{self.tr_("file_1")}',
             self.df1['N-грамма'].nunique(), '#A8B58A'),
            (f'{self.tr_("stat_total").split(":")[0]}\n{self.tr_("file_2")}',
             int(self.df2['F'].sum()), '#2D3A47'),
            (f'{self.tr_("stat_unique").split(":")[0]}\n{self.tr_("file_2")}',
             self.df2['N-грамма'].nunique(), '#A8B58A'),
        ]
        labels = [d[0] for d in data]
        values = [d[1] for d in data]
        colors = [d[2] for d in data]
        bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('N')
        ax.set_title(self.tr_('graph_bar'), fontsize=14, fontweight='bold')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 5, str(val),
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
        canvas.draw()
        layout.addWidget(canvas)
        close_btn = QPushButton(self.tr_('close_btn'))
        close_btn.clicked.connect(win.close)
        self._style_btn(close_btn, 'close')
        layout.addWidget(close_btn)
        win.show()

    def show_top_words_chart_dialog(self):
        if self.df1 is None and self.df2 is None:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_data'))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr_('graph_top'))
        self._strip_whats_this(dialog)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(self.tr_('choose_file')))
        rb1 = QRadioButton(self.tr_('file_1'))
        rb2 = QRadioButton(self.tr_('file_2'))
        if self.df1 is None:
            rb1.setEnabled(False); rb2.setChecked(True)
        elif self.df2 is None:
            rb2.setEnabled(False); rb1.setChecked(True)
        else:
            rb1.setChecked(True)
        layout.addWidget(rb1)
        layout.addWidget(rb2)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dialog.accept)
        bb.rejected.connect(dialog.reject)
        layout.addWidget(bb)
        if dialog.exec_() == QDialog.Accepted:
            self.show_top_words_chart(1 if rb1.isChecked() else 2)

    def show_top_words_chart(self, file_num):
        df = self.df1 if file_num == 1 else self.df2
        if df is None:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_data'))
            return

        def plot_top(fig, df_local):
            ax = fig.add_subplot(111)
            top = df_local.nlargest(10, 'F')[['N-грамма', 'F']]
            bars = ax.barh(range(len(top)), top['F'], color='#B46A82')
            ax.set_yticks(range(len(top)))
            ax.set_yticklabels(top['N-грамма'])
            ax.set_xlabel('F')
            ax.set_title(self.tr_('graph_top'), fontsize=14, fontweight='bold')
            ax.invert_yaxis()
            for bar, val in zip(bars, top['F']):
                ax.text(bar.get_width() + 1,
                        bar.get_y() + bar.get_height() / 2,
                        str(val), va='center', fontsize=10)
        self.create_figure(plot_top, df)

    def show_diff_chart(self):
        def plot_diff(fig, df):
            ax = fig.add_subplot(111)
            freqs = df['F'].value_counts().sort_index()
            freqs = freqs[freqs.index <= 20]
            ax.bar(freqs.index, freqs.values, color='#B46A82')
            ax.set_xlabel('F')
            ax.set_ylabel('N')
            ax.set_title(self.tr_('graph_rank'), fontsize=14, fontweight='bold')
        self.create_figure(plot_diff)

    def show_histogram(self):
        def plot_hist(fig, df):
            ax = fig.add_subplot(111)
            ax.hist(df['F'], bins=30, alpha=0.7, color='#5bb9aa',
                    edgecolor='black')
            ax.set_xlabel('F')
            ax.set_ylabel('N')
            ax.set_title(self.tr_('graph_hist'), fontsize=14, fontweight='bold')
            ax.set_yscale('log')
        self.create_figure(plot_hist)

    def show_scatter_plot(self):
        def plot_scatter(fig, df):
            ax = fig.add_subplot(111)
            ax.scatter(df['Ранг'], df['F'], alpha=0.5, c='#5bb9aa', s=30)
            ax.set_xlabel('Rank')
            ax.set_ylabel('F')
            ax.set_title(self.tr_('graph_zipf'), fontsize=14, fontweight='bold')
            ax.set_xscale('log')
            ax.set_yscale('log')
        self.create_figure(plot_scatter)

    def show_comparison_table(self):
        if self.df1 is None or self.df2 is None:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_two'))
            return
        try:
            rows = compare_frequencies(self.df1, self.df2)
        except Exception as e:
            QMessageBox.critical(self, self.tr_('error_title'), str(e))
            return

        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr_('comparison_group'))
        self._strip_whats_this(dialog)
        dialog.resize(1200, 700)
        layout = QVBoxLayout(dialog)

        filter_row = QHBoxLayout()
        filter_check = QCheckBox(self.tr_('filter_significant'))
        filter_row.addWidget(filter_check)
        filter_row.addWidget(QLabel("🔍"))
        search_input = QLineEdit()
        search_input.setPlaceholderText(self.tr_('search_placeholder'))
        filter_row.addWidget(search_input)
        filter_row.addStretch()
        info = QLabel(f"0 / {len(rows)}")
        filter_row.addWidget(info)
        layout.addLayout(filter_row)

        headers = [
            self.tr_('comp_header_word'), self.tr_('comp_header_f1'),
            self.tr_('comp_header_f2'), self.tr_('comp_header_ll'),
            self.tr_('comp_header_chi'), self.tr_('comp_header_lr'),
            self.tr_('comp_header_p'), self.tr_('comp_header_status'),
        ]
        table = QTableWidget()
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setSortingEnabled(True)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for i in range(1, len(headers)):
            table.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeToContents)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(table)

        def populate():
            sig = filter_check.isChecked()
            wf = search_input.text().strip().lower()
            filtered = [
                r for r in rows
                if (not sig or r['LL'] >= 3.84)
                and (not wf or wf in r['word'].lower())
            ]
            filtered.sort(key=lambda r: -r['LL'])
            table.setSortingEnabled(False)
            table.setRowCount(len(filtered))
            for i, r in enumerate(filtered):
                if r['direction'] == 'only1':
                    status = self.tr_('status_only1')
                elif r['direction'] == 'only2':
                    status = self.tr_('status_only2')
                elif r['LL'] >= 3.84:
                    status = (self.tr_('status_up1') if r['log_ratio'] > 0
                              else self.tr_('status_up2'))
                else:
                    status = self.tr_('status_approx')
                items = [
                    r['word'], str(r['F1']), str(r['F2']),
                    f"{r['LL']:.2f}", f"{r['chi2']:.2f}",
                    f"{r['log_ratio']:+.2f}", r['significance'], status,
                ]
                for j, text in enumerate(items):
                    table.setItem(i, j, QTableWidgetItem(text))
            table.setSortingEnabled(True)
            info.setText(self.tr_('shown_count').format(len(filtered), len(rows)))

        filter_check.stateChanged.connect(populate)
        search_input.textChanged.connect(populate)
        populate()

        btn_row = QHBoxLayout()

        export_btn = QPushButton(self.tr_('export_btn'))
        export_btn.clicked.connect(lambda: self._export_comparison(rows))
        self._style_btn(export_btn, 'comparison')
        btn_row.addWidget(export_btn)

        help_btn = QPushButton(self.tr_('help_btn'))
        help_btn.clicked.connect(self._show_comparison_help)
        self._style_btn(help_btn, 'metrics')
        btn_row.addWidget(help_btn)

        btn_row.addStretch()

        close_btn = QPushButton(self.tr_('close_btn'))
        close_btn.clicked.connect(dialog.accept)
        self._style_btn(close_btn, 'close2')
        btn_row.addWidget(close_btn)

        layout.addLayout(btn_row)
        dialog.exec_()

    def _export_comparison(self, rows):
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr_('dialog_export'), "", "Excel (*.xlsx)")
        if not path:
            return
        try:
            pd.DataFrame(rows).to_excel(path, index=False)
            QMessageBox.information(self, self.tr_('success_title'),
                                    self.tr_('export_done').format(path))
        except Exception as e:
            QMessageBox.critical(self, self.tr_('error_title'), str(e))

    def _show_metrics_help(self):
        """Открывает окно справки по метрикам лексического разнообразия."""
        msg = QMessageBox(self)
        msg.setWindowTitle(self.tr_('metrics_help_title'))
        msg.setTextFormat(Qt.RichText)
        msg.setText(self.tr_('metrics_help_text'))
        self._strip_whats_this(msg)
        msg.exec_()

    def _show_comparison_help(self):
        """Открывает окно справки по сравнительному анализу частот."""
        msg = QMessageBox(self)
        msg.setWindowTitle(self.tr_('comparison_help_title'))
        msg.setTextFormat(Qt.RichText)
        msg.setText(self.tr_('comparison_help_text'))
        self._strip_whats_this(msg)
        msg.exec_()

    def show_metrics_dialog(self):
        if self.df1 is None and self.df2 is None:
            QMessageBox.warning(self, self.tr_('error_title'), self.tr_('error_no_data'))
            return
        m1 = lexical_metrics(self.df1['F'].tolist()) if self.df1 is not None else None
        m2 = lexical_metrics(self.df2['F'].tolist()) if self.df2 is not None else None

        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr_('metrics_group'))
        self._strip_whats_this(dialog)
        dialog.resize(700, 500)
        layout = QVBoxLayout(dialog)

        metrics = [
            ('N', self.tr_('metric_N'), False),
            ('V', self.tr_('metric_V'), False),
            ('TTR', self.tr_('metric_TTR'), True),
            ('Herdan', self.tr_('metric_Herdan'), True),
            ('Guiraud', self.tr_('metric_Guiraud'), True),
            ('Simpson', self.tr_('metric_Simpson'), True),
            ('Shannon', self.tr_('metric_Shannon'), True),
        ]
        table = QTableWidget()
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels(
            [self.tr_('metric_col'), self.tr_('file_1'), self.tr_('file_2')])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setRowCount(len(metrics))
        for i, (key, label, is_float) in enumerate(metrics):
            table.setItem(i, 0, QTableWidgetItem(label))
            v1 = (f"{m1[key]:.4f}" if is_float else str(m1[key])) if m1 else "—"
            v2 = (f"{m2[key]:.4f}" if is_float else str(m2[key])) if m2 else "—"
            table.setItem(i, 1, QTableWidgetItem(v1))
            table.setItem(i, 2, QTableWidgetItem(v2))
        layout.addWidget(table)
        expl = QLabel(self.tr_('metrics_info'))
        expl.setWordWrap(True)
        layout.addWidget(expl)

        btn_row = QHBoxLayout()
        help_btn = QPushButton(self.tr_('help_btn'))
        help_btn.clicked.connect(self._show_metrics_help)
        self._style_btn(help_btn, 'metrics')
        btn_row.addWidget(help_btn)
        btn_row.addStretch()
        close_btn = QPushButton(self.tr_('close_btn'))
        close_btn.clicked.connect(dialog.accept)
        self._style_btn(close_btn, 'close2')
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)
        dialog.exec_()

    def show_kwic_dialog(self):
        if self.source_text1 is None and self.source_text2 is None:
            QMessageBox.warning(self, self.tr_('error_title'),
                                self.tr_('error_source_missing'))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr_('kwic_group'))
        self._strip_whats_this(dialog)
        dialog.resize(1100, 650)
        layout = QVBoxLayout(dialog)

        form = QHBoxLayout()
        form.addWidget(QLabel(self.tr_('kwic_word')))
        word_input = QLineEdit()
        form.addWidget(word_input)
        form.addWidget(QLabel(self.tr_('kwic_window')))
        window_spin = QSpinBox()
        window_spin.setRange(1, 20)
        window_spin.setValue(5)
        form.addWidget(window_spin)
        form.addWidget(QLabel(self.tr_('kwic_source')))
        source_combo = QComboBox()
        if self.source_text1 is not None:
            source_combo.addItem(self.tr_('file_1'), 1)
        if self.source_text2 is not None:
            source_combo.addItem(self.tr_('file_2'), 2)
        form.addWidget(source_combo)
        search_btn = QPushButton(self.tr_('kwic_search'))
        self._style_btn(search_btn, 'kwic')
        form.addWidget(search_btn)
        layout.addLayout(form)

        table = QTableWidget()
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(
            [self.tr_('kwic_context_col'), self.tr_('kwic_position_col')])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(table)

        status = QLabel(self.tr_('kwic_status_enter'))
        layout.addWidget(status)

        def do_search():
            word = word_input.text().strip()
            if not word:
                status.setText(self.tr_('kwic_word_required'))
                return
            src = source_combo.currentData()
            text = self.source_text1 if src == 1 else self.source_text2
            if text is None:
                status.setText(self.tr_('error_source_missing'))
                return
            results = kwic(text, word, window=window_spin.value())
            table.setRowCount(len(results))
            for i, r in enumerate(results):
                ctx = f"{r['left']}  «{r['match']}»  {r['right']}"
                table.setItem(i, 0, QTableWidgetItem(ctx))
                table.setItem(i, 1, QTableWidgetItem(str(r['char_pos'])))
            status.setText(self.tr_('kwic_found').format(len(results)))

        search_btn.clicked.connect(do_search)
        word_input.returnPressed.connect(do_search)

        close_btn = QPushButton(self.tr_('close_btn'))
        close_btn.clicked.connect(dialog.accept)
        self._style_btn(close_btn, 'close2')
        layout.addWidget(close_btn)
        dialog.exec_()

    def show_collocations_dialog(self):
        if self.source_text1 is None and self.source_text2 is None:
            QMessageBox.warning(self, self.tr_('error_title'),
                                self.tr_('error_source_missing'))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr_('coll_group'))
        self._strip_whats_this(dialog)
        dialog.resize(900, 650)
        layout = QVBoxLayout(dialog)

        form = QHBoxLayout()
        form.addWidget(QLabel(self.tr_('coll_n')))
        n_combo = QComboBox()
        n_combo.addItem(self.tr_('coll_bigrams'), 2)
        n_combo.addItem(self.tr_('coll_trigrams'), 3)
        form.addWidget(n_combo)
        form.addWidget(QLabel(self.tr_('coll_min_freq')))
        min_freq_spin = QSpinBox()
        min_freq_spin.setRange(1, 1000)
        min_freq_spin.setValue(3)
        form.addWidget(min_freq_spin)
        form.addWidget(QLabel(self.tr_('coll_metric')))
        metric_combo = QComboBox()
        metric_combo.addItem(self.tr_('coll_pmi'), "pmi")
        metric_combo.addItem(self.tr_('coll_tscore'), "t-score")
        metric_combo.addItem(self.tr_('coll_freq'), "frequency")
        form.addWidget(metric_combo)
        form.addWidget(QLabel(self.tr_('coll_source')))
        source_combo = QComboBox()
        if self.source_text1 is not None:
            source_combo.addItem(self.tr_('file_1'), 1)
        if self.source_text2 is not None:
            source_combo.addItem(self.tr_('file_2'), 2)
        form.addWidget(source_combo)
        calc_btn = QPushButton(self.tr_('coll_calc'))
        self._style_btn(calc_btn, 'coll')
        form.addWidget(calc_btn)
        layout.addLayout(form)

        table = QTableWidget()
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels([
            self.tr_('coll_ngram_col'), self.tr_('coll_freq_col'),
            self.tr_('coll_score_col')])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        layout.addWidget(table)

        status = QLabel(self.tr_('coll_status_configure'))
        layout.addWidget(status)

        def do_calc():
            src = source_combo.currentData()
            text = self.source_text1 if src == 1 else self.source_text2
            if text is None:
                status.setText(self.tr_('error_source_missing'))
                return
            results = collocations(
                text, n=n_combo.currentData(),
                min_freq=min_freq_spin.value(),
                metric=metric_combo.currentData(), top_k=200)
            table.setRowCount(len(results))
            for i, r in enumerate(results):
                table.setItem(i, 0, QTableWidgetItem(' '.join(r['ngram'])))
                table.setItem(i, 1, QTableWidgetItem(str(r['freq'])))
                table.setItem(i, 2, QTableWidgetItem(f"{r['score']:.3f}"))
            status.setText(self.tr_('coll_found').format(len(results)))

        calc_btn.clicked.connect(do_calc)

        close_btn = QPushButton(self.tr_('close_btn'))
        close_btn.clicked.connect(dialog.accept)
        self._style_btn(close_btn, 'close2')
        layout.addWidget(close_btn)
        dialog.exec_()

    def show_info(self):
        msg = QMessageBox(self)
        msg.setWindowTitle(self.tr_('btn_about'))
        msg.setTextFormat(Qt.RichText)
        if self.lang == 'ru':
            text = (
            '<p><b>LexAnalysis 2.0</b></p>'
            '<p>Приложение предназначено для количественного сопоставления '
            'лексики двух текстов (корпусов) и анализа словарного состава '
            'каждого из них. Оно позволяет филологам, студентам и '
            'преподавателям получать объективные статистические '
            'характеристики текста без ручной обработки данных.</p>'

            '<p><b>Основные возможности</b></p>'
            '<ul>'
            '<li>Загрузка данных из файлов .txt (с автоматической '
            'лемматизацией) и .xlsx (готовых частотных таблиц)</li>'
            '<li>Статистика по каждому тексту: общее число слов, число '
            'уникальных лемм, наиболее частотное слово</li>'
            '<li>Облака слов: все слова, уникальные слова, сравнительное '
            'облако для двух текстов</li>'
            '<li>Графики: круговая диаграмма, столбчатая диаграмма, топ-10 '
            'частотных слов, распределение частот, гистограмма, соотношение '
            'ранга и частоты (закон Ципфа)</li>'
            '<li>Сравнительный анализ частот: log-likelihood (G²), '
            'χ² Пирсона, log₂ ratio; фильтрация значимых различий и поиск '
            'по слову</li>'
            '<li>Метрики лексического разнообразия: TTR, Herdan, Guiraud, '
            'Simpson diversity, Shannon entropy</li>'
            '<li>KWIC – вхождения слова с контекстом ±N слов</li>'
            '<li>Коллокации: биграммы и триграммы, ранжированные по PMI, '
            't-score или частоте</li>'
            '<li>Экспорт результатов в Excel</li>'
            '<li>Поддержка древнерусской графики</li>'
            '<li>Выбор темы и языка</li>'
            '</ul>'

            '<p><b>Разработано</b></p>'
            '<p>Студентами ИжГТУ имени М.Т. Калашникова</p>'

            '<p>© 2026</p>'
        )
        else:
            text = (
                '<p><b>LexAnalysis 2.0</b></p>'
                '<p>The application is designed for quantitative comparison of the '
                'vocabulary of two texts (corpora) and analysis of the vocabulary '
                'of each of them. It allows philologists, students and teachers to '
                'obtain objective statistical characteristics of a text without '
                'manual data processing.</p>'

                '<p><b>Key features</b></p>'
                '<ul>'
                '<li>Data loading from .txt files (with automatic lemmatisation) '
                'and .xlsx files (pre-computed frequency tables)</li>'
                '<li>Statistics for each text: total word count, number of unique '
                'lemmas, most frequent word</li>'
                '<li>Word clouds: all words, unique words, comparative cloud for '
                'two texts</li>'
                '<li>Charts: pie chart, bar chart, top-10 most frequent words, '
                'frequency distribution, histogram, rank-frequency relationship '
                '(Zipf\'s law)</li>'
                '<li>Frequency comparison: log-likelihood (G²), Pearson\'s χ², '
                'log₂ ratio; filtering of significant differences and word search</li>'
                '<li>Lexical diversity metrics: TTR, Herdan, Guiraud, Simpson '
                'diversity, Shannon entropy</li>'
                '<li>KWIC – word occurrences with ±N words of context</li>'
                '<li>Collocations: bigrams and trigrams ranked by PMI, t-score '
                'or frequency</li>'
                '<li>Export of results to Excel</li>'
                '<li>Support for Old Russian script</li>'
                '<li>Theme and language selection</li>'
                '</ul>'

                '<p><b>Developed by</b></p>'
                '<p>Students of Izhevsk State Technical University named after '
                'M.T. Kalashnikov</p>'
                '<p>© 2026</p>'
            )
        msg.setText(text)
        self._strip_whats_this(msg)
        msg.exec_()


def main():
    app = QApplication(sys.argv)
    window = WordCloudApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()