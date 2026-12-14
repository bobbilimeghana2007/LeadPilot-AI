"""Main Flask application factory and entry point for LeadPilot AI."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from flask_login import LoginManager
from flask_wtf.csrf import CSRFError, CSRFProtect

from config import Config
from database import User, db

load_dotenv()

csrf = CSRFProtect()
login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message = "Please sign in to access your LeadPilot AI workspace."
login_manager.login_message_category = "warning"
login_manager.session_protection = "strong"


@login_manager.user_loader
def load_user(user_id: str) -> Optional[User]:
    if not user_id.isdigit():
        return None
    return db.session.get(User, int(user_id))


def create_app(config_class: type[Config] = Config) -> Flask:
    """Create and configure the LeadPilot AI Flask application."""
    app = Flask(__name__)
    app.config.from_object(config_class)

    Path(app.config["INSTANCE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    db.init_app(app)
    csrf.init_app(app)
    login_manager.init_app(app)

    from routes.auth import auth_bp
    from routes.leads import leads_bp
    from routes.main import main_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(leads_bp)
    app.register_blueprint(main_bp)

    @app.context_processor
    def inject_app_globals():
        return {
            "app_name": app.config["APP_NAME"],
            "app_subtitle": app.config["APP_SUBTITLE"],
            "high_threshold_pct": int(app.config["HIGH_PRIORITY_THRESHOLD"] * 100),
            "medium_threshold_pct": int(app.config["MEDIUM_PRIORITY_THRESHOLD"] * 100),
        }

    @app.errorhandler(CSRFError)
    def handle_csrf_error(err: CSRFError):
        if request.path.startswith("/api/"):
            return jsonify({"error": "CSRF token missing or expired."}), 400
        return render_template("errors/404.html", code=400, title="Security Token Expired", message="Your form session expired. Please refresh and try again."), 400

    @app.errorhandler(404)
    def handle_404(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Resource not found."}), 404
        return render_template("errors/404.html", code=404, title="Page Not Found", message="The requested page or lead record could not be found."), 404

    @app.errorhandler(413)
    def handle_413(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Uploaded file exceeds 5 MB limit."}), 413
        return render_template("errors/404.html", code=413, title="File Too Large", message="Uploaded file exceeds the 5 MB security limit."), 413

    @app.errorhandler(500)
    def handle_500(err):
        app.logger.exception("Unhandled server error: %s", err)
        if request.path.startswith("/api/"):
            return jsonify({"error": "An internal server error occurred."}), 500
        return render_template("errors/404.html", code=500, title="Internal Server Error", message="Something went wrong while processing your request."), 500

    with app.app_context():
        db.create_all()

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
