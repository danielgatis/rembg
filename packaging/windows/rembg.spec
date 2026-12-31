# -*- mode: python ; coding: utf-8 -*-
import os

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

# SPECPATH is the directory of this file, set by PyInstaller.
ROOT = os.path.abspath(os.path.join(SPECPATH, '..', '..'))

datas = []
datas += collect_data_files('gradio_client')
datas += collect_data_files('gradio')
datas += collect_data_files('safehttpx')
datas += collect_data_files('groovy')

binaries = []

# Collect onnxruntime (works for both CPU and GPU versions)
# The pip packages are named differently (onnxruntime vs onnxruntime-gpu)
# but both install the Python module as 'onnxruntime'
try:
    datas += collect_data_files('onnxruntime')
    binaries += collect_dynamic_libs('onnxruntime')
except Exception:
    pass

a = Analysis(
    ['entrypoint.py'],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        # Core dependencies
        'numpy',
        'PIL',
        'scipy',
        'scipy.ndimage',
        'pymatting',
        'pymatting.alpha',
        'pymatting.foreground',
        'pymatting.util',
        'tqdm',
        'certifi',
        'fastjsonschema',
        'onnxruntime',
        # CLI dependencies
        'click',
        'uvicorn',
        'fastapi',
        'starlette',
        'starlette.responses',
        'aiohttp',
        'gradio',
        'watchdog',
        'multipart',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    module_collection_mode={
        'gradio': 'py',
    },
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='rembg',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='rembg',
)
