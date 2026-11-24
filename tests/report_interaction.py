"""Drive report.html in Qt WebEngine (helper for tests/test_report.py): prints the results as JSON."""
import sys, json
from PySide6.QtCore import QUrl, QTimer
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineCore import QWebEnginePage
app = QApplication(sys.argv[:1] + ["--disable-gpu"])
page = QWebEnginePage()
steps = [
 ("ready", "document.body.dataset.ready"),
 ("circles_all", "document.querySelectorAll('#svg circle').length"),
 ("hover", "document.querySelector('#svg circle').dispatchEvent(new MouseEvent('mouseenter')); document.getElementById('info').textContent"),
 ("play", "document.getElementById('play').click(); document.getElementById('play').textContent"),
 ("wait", None),
 ("during_play", "JSON.stringify({ph: st.ph, playing: st.playing, circles: document.querySelectorAll('#svg circle').length, text: document.getElementById('phtext').textContent})"),
 ("range", "setRange(1000, 3000); JSON.stringify({a: st.a, b: st.b, gaze: document.getElementById('gaze-window').dataset.value, circles: document.querySelectorAll('#svg circle').length})"),
 ("palette", "const p=document.getElementById('palette'); p.value='magma'; p.dispatchEvent(new Event('change')); document.getElementById('legendtext').textContent"),
 ("weight", "const w=document.getElementById('weight'); w.value='gaze'; w.dispatchEvent(new Event('change')); JSON.stringify({n: heatCache.n, inside: +document.getElementById('gaze-inside').dataset.value})"),
]
out = {}
def run(i=0):
    if i == len(steps):
        print(json.dumps(out, indent=1)); app.quit(); return
    name, js = steps[i]
    if js is None:
        QTimer.singleShot(1500, lambda: run(i + 1)); return
    def got(v): out[name] = v; run(i + 1)
    page.runJavaScript(js, 0, got)
page.loadFinished.connect(lambda ok: QTimer.singleShot(1500, run))
page.load(QUrl.fromLocalFile(sys.argv[1]))
QTimer.singleShot(30000, app.quit)
app.exec()
