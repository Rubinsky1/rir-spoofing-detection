"""One local server, one detector. Uploaded audio stays in memory."""

from io import BytesIO
from urllib.parse import unquote

from flask import Flask, Response, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from analysis.apply_rir import apply_rir
from model import storage
from model.audio.preprocessing import DURATION
from model.checkpoints import read_checkpoint
from model.config import MAX_UPLOAD_BYTES
from model.errors import InvalidAudioError
from model.inference import Scorer
from model.voices.recordings import has_demo_response


def upload() -> BytesIO:
    """The browser posts raw bytes. A filename never becomes a server path."""

    body = request.get_data(cache=False)
    if not body:
        raise BadRequest("No file received")
    return BytesIO(body)


def create_app(checkpoint: str) -> Flask:
    """Load the selected detector before accepting requests."""

    app = Flask(
        __name__,
        static_folder=storage.ROOT / "frontend/dist",
        static_url_path="",
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    scorer = Scorer(read_checkpoint(checkpoint).build())

    @app.get("/")
    def index() -> Response:
        return app.send_static_file("index.html")

    @app.get("/api/info")
    def info() -> dict[str, object]:
        """Tell the recorder whether its optional impulse is installed."""

        return {
            "checkpoint": checkpoint,
            "seconds": DURATION,
            "extraRir": has_demo_response(),
        }

    @app.post("/api/analyse")
    def analyse() -> dict[str, object]:
        audio = upload()
        filename = unquote(request.headers.get("X-Filename", "unknown"))
        return scorer.predict(audio, filename, audio.getbuffer().nbytes)

    @app.post("/api/manipulate-rir")
    def reverb() -> Response | tuple[dict[str, str], int]:
        audio = upload()
        try:
            return Response(apply_rir(audio), mimetype="audio/wav")
        except InvalidAudioError:
            raise
        except (OSError, ValueError, RuntimeError):
            return {
                "error": "Check the demo impulse with rir.py fetch-rir."
            }, 503

    @app.errorhandler(InvalidAudioError)
    def invalid_audio(error: InvalidAudioError) -> tuple[dict[str, str], int]:
        return {"error": str(error)}, 400

    @app.errorhandler(BadRequest)
    def invalid_request(error: BadRequest) -> tuple[dict[str, str], int]:
        return {"error": error.description}, 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(error: RequestEntityTooLarge) -> tuple[dict[str, str], int]:
        return {"error": "The upload exceeds 100 MiB."}, 413

    return app


def serve(checkpoint: str, port: int) -> None:
    """Serve the build and handle one analysis at a time across browser tabs."""

    app = create_app(checkpoint)
    app.run(
        host="127.0.0.1",
        port=port,
        threaded=False,
        debug=False,
        use_reloader=False,
    )
