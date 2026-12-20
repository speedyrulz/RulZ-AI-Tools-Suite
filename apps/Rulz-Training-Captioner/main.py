import ctypes
import sys

from PySide6.QtWidgets import QApplication

from captioner import backend, config, theme
from captioner.look_dialog import ChooseLookDialog
from captioner.main_window import MainWindow


def main():
    try:  # own taskbar group/icon instead of python.exe's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Rulz.TrainingCaptioner")
    except Exception:
        pass
    app = QApplication(sys.argv)
    app.setApplicationName("Rulz Training Captioner")
    app.setWindowIcon(theme.icon())
    backend.allow_large_images()
    s = config.load_settings()
    theme.set_look(s["ui"] == "new", s["page_size"])  # the new look (2.4.0 preview) when it was chosen
    if s.get("theme") in (theme.DARK, theme.LIGHT):
        theme.apply(app, s["theme"])
    else:  # first launch: ask once, remember the answer
        theme.apply(app, theme.DARK)
        if not config.background_mode():   # an agent testing: Dark for this run, nothing asked or saved
            dlg = ChooseLookDialog()
            dlg.exec()
            s["theme"] = dlg.result_theme()
            config.save_settings(s)
            theme.apply(app, s["theme"])
    w = MainWindow()
    w.showMinimized() if config.background_mode() else w.show()
    w.start_receiving()  # folders other RulZ apps hand over (Send to); only here, once the window is up
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
