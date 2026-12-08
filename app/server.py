import json
from http.server import HTTPServer, SimpleHTTPRequestHandler

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
    
from src.prediction.breed_predictor import predict_breed

class Handler(SimpleHTTPRequestHandler):
    def send_json(self, status, payload):
        response = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_json(400, {"error": "The uploaded file is missing or invalid."})
            return

        if content_length <= 0:
            self.send_json(400, {"error": "Please upload an image file."})
            return

        image = self.rfile.read(content_length)
        if len(image) != content_length:
            self.send_json(400, {"error": "The uploaded file was incomplete."})
            return

        if not image.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
            self.send_json(
                400,
                {"error": "Please upload a JPG, JPEG, or PNG image."},
            )
            return

        try:
            result = predict_breed(image)
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return

        self.send_json(200, result)


HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
