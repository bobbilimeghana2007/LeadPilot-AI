"""Authentication and user profile routes for LeadPilot AI."""
from __future__ import annotations

import re
from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from database import User, db

auth_bp = Blueprint("auth", __name__)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        identifier = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        remember = bool(request.form.get("remember"))

        if not identifier or not password:
            flash("Please provide both your username/email and password.", "danger")
            return render_template("login.html", identifier=identifier), 400

        user = User.query.filter(
            (User.username == identifier) | (User.email == identifier.lower())
        ).first()

        if user is None or not user.check_password(password):
            flash("Invalid username/email or password.", "danger")
            return render_template("login.html", identifier=identifier), 401

        login_user(user, remember=remember)
        flash(f"Welcome back, {user.full_name or user.username}.", "success")
        next_page = request.args.get("next")
        if next_page and next_page.startswith("/") and not next_page.startswith("//"):
            return redirect(next_page)
        return redirect(url_for("main.dashboard"))

    return render_template("login.html", identifier="")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        full_name = (request.form.get("full_name") or "").strip()
        company_name = (request.form.get("company_name") or "").strip()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        errors = []
        if not USERNAME_REGEX.match(username):
            errors.append("Username must be 3–32 characters (letters, digits, ., _, -).")
        if not EMAIL_REGEX.match(email):
            errors.append("Please enter a valid email address.")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters long.")
        if password != confirm_password:
            errors.append("Password confirmation does not match.")

        if not errors:
            if User.query.filter_by(username=username).first():
                errors.append("That username is already registered.")
            if User.query.filter_by(email=email).first():
                errors.append("That email address is already registered.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return (
                render_template(
                    "register.html",
                    form_data={
                        "username": username,
                        "email": email,
                        "full_name": full_name,
                        "company_name": company_name,
                    },
                ),
                400,
            )

        user = User(
            username=username,
            email=email,
            full_name=full_name or username,
            company_name=company_name or "Independent Workspace",
        )
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        login_user(user)
        flash("Account created successfully. Welcome to LeadPilot AI!", "success")
        return redirect(url_for("main.dashboard"))

    return render_template("register.html", form_data={})


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash("You have been signed out securely.", "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    if request.method == "POST":
        action = request.form.get("action", "update_profile")

        if action == "update_profile":
            full_name = (request.form.get("full_name") or "").strip()
            company_name = (request.form.get("company_name") or "").strip()
            email = (request.form.get("email") or "").strip().lower()

            if not EMAIL_REGEX.match(email):
                flash("Please enter a valid email address.", "danger")
                return redirect(url_for("auth.profile"))

            existing = User.query.filter(User.email == email, User.id != current_user.id).first()
            if existing:
                flash("That email address is already in use by another account.", "danger")
                return redirect(url_for("auth.profile"))

            current_user.full_name = full_name or current_user.username
            current_user.company_name = company_name or "Independent Workspace"
            current_user.email = email
            db.session.commit()
            flash("Profile details updated.", "success")
            return redirect(url_for("auth.profile"))

        if action == "change_password":
            current_pw = request.form.get("current_password") or ""
            new_pw = request.form.get("new_password") or ""
            confirm_pw = request.form.get("confirm_password") or ""

            if not current_user.check_password(current_pw):
                flash("Current password is incorrect.", "danger")
                return redirect(url_for("auth.profile"))
            if len(new_pw) < 8:
                flash("New password must be at least 8 characters long.", "danger")
                return redirect(url_for("auth.profile"))
            if new_pw != confirm_pw:
                flash("New password confirmation does not match.", "danger")
                return redirect(url_for("auth.profile"))

            current_user.set_password(new_pw)
            db.session.commit()
            flash("Password changed successfully.", "success")
            return redirect(url_for("auth.profile"))

    return render_template("profile.html")
