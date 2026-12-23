import sys, faulthandler, http.server, threading
faulthandler.enable()
sys.path.insert(0,'.')
from PySide6.QtCore import QCoreApplication, QTimer, QEventLoop
from rulz_comfy_launcher.comfyapi import StatusPoller
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s):
        b=b'{"exec_info":{"queue_remaining":0}}'; s.send_response(200); s.send_header("Content-Length",str(len(b))); s.end_headers(); s.wfile.write(b)
    def log_message(*a): pass
srv=http.server.ThreadingHTTPServer(("127.0.0.1",0),H); threading.Thread(target=srv.serve_forever,daemon=True).start()
app=QCoreApplication([])
p=StatusPoller(interval_ms=100, deadline_ms=int(sys.argv[1])); 
import inspect; print([n for n in dir(p) if not n.startswith('__') and n in StatusPoller.__dict__])
p.watch("a", f"http://127.0.0.1:{srv.server_port}")
QTimer.singleShot(3000, app.quit); app.exec(); print("survived")
