# PyInstaller entry point for the PySide6 desktop graph calculator.
from PyInstaller.utils.hooks import collect_data_files

a = Analysis(
    ["launch_gui.py"],
    pathex=["."],
    binaries=[],
    datas=[("app/fonts", "app/fonts")] + collect_data_files("imageio_ffmpeg"),
    hiddenimports=["PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets",
                   "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
                   "imageio_ffmpeg"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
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
    name="LiSSARA Core",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)
