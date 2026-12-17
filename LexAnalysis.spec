# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for LexAnalysis.
Build with:  pyinstaller --clean --noconfirm LexAnalysis.spec
"""
from PyInstaller.utils.hooks import collect_all, collect_data_files

datas = [
    ('Libron-Regular.ttf',       '.'),
    ('Libron-Bold.ttf',          '.'),
    ('Libron-Italic.ttf',        '.'),
	('Libron-BoldItalic.ttf',    '.'),
    ('menaionunicode.otf',       '.'),
    ('kirill_and_mephodius.jpg', '.'),
]

datas += collect_data_files('pymorphy3_dicts_ru')

wc_datas, wc_binaries, wc_hidden = collect_all('wordcloud')
datas        += wc_datas
binaries      = wc_binaries
hiddenimports = wc_hidden

hiddenimports += [
    'matplotlib.backends.backend_qt5agg',
    'pymorphy3',
    'pymorphy3_dicts_ru',
    'pkg_resources',
    'importlib_resources',
]

a = Analysis(
    ['lexanalysis.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # test_analysis.py is not imported by the app, so it is NOT bundled.
    excludes=['tkinter', 'pytest', 'test_analysis', 'IPython', 'jupyter'],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='LexAnalysis',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='app.ico' if __import__('os').path.exists('app.ico') else None,
)