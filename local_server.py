"""Local development server for static UI and Python analysis."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from api.analyze import handler

class LocalHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0]=="/api/analyze":handler.do_GET(self)
        else:super().do_GET()
    def do_POST(self):
        if self.path.split("?")[0]=="/api/analyze":handler.do_POST(self)
        else:self.send_error(404)
    send_json=handler.send_json

if __name__=="__main__":
    print("Open http://localhost:8000")
    ThreadingHTTPServer(("127.0.0.1",8000),LocalHandler).serve_forever()
