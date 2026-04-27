"""
Multi-Specialty Hospital Diagnostic System
Professional hospital website with dashboard and per-department diagnostic for new patients.
Individual disease prediction by adjusting parameters per category — no trained-data statistics.
"""
import io
import json
from os import getenv, environ
import textwrap
from pathlib import Path
import base64
import mimetypes
import re
import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.param_config import get_param_config, get_default_patient_data, get_feature_names
from utils.disease_mapper import (
    predict_all_diseases,
    get_top_diseases,
    get_diseases_by_risk,
    get_department_disease_count,
)
from utils.xai_explainer import generate_disease_explanation_xai, create_comparison_data
from utils.combined_predictor import predict_combined, TARGETS_BY_CATEGORY
from utils.db_client import save_prediction_event
from utils.db_client import fetch_events
from utils.db_client import get_db_status
from utils.db_client import get_target_info, ensure_collection, get_last_error
from utils.db_client import verify_audit_chain
from utils.db_client import upsert_patient, find_patient, find_events_by_contact
from utils.db_client import compute_patient_key, encrypt_identity, find_events_by_contact as _find_by_contact
from utils.db_client import compute_event_key, encrypt_blob, decrypt_blob, get_event_by_id, set_event_identity_cipher

# Page config
load_dotenv()
px.defaults.template = "simple_white"
px.defaults.color_discrete_sequence = ["#1565c0", "#42a5f5", "#90caf9", "#0d47a1", "#81d4fa", "#1976d2"]
st.set_page_config(
    page_title="Multi-Specialty Hospital | Diagnostic System",
    page_icon="https://img.icons8.com/color/48/hospital.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional hospital styling
HOSPITAL_CSS = """
<style>
    html { scroll-behavior: smooth; }
    /* Header & nav */
    .main-header {
        background: linear-gradient(135deg, #0d47a1 0%, #1565c0 50%, #0d47a1 100%);
        color: white;
        padding: 1rem 2rem;
        margin: -1rem -1rem 2rem -1rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .main-header .logo-area { display:flex; align-items:center; justify-content:center; gap:0.75rem; }
    .main-header .hospital-name { text-align:center; }
    .main-header h1 { margin: 0; font-size: 1.75rem; font-weight: 600; }
    .main-header p { margin: 0.25rem 0 0 0; opacity: 0.95; font-size: 0.95rem; }
    .nav-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-top: 1rem;
        justify-content: center;
    }
    .nav-pills a {
        background: rgba(255,255,255,0.2);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        text-decoration: none;
        font-weight: 500;
        transition: background 0.2s;
    }
    .nav-pills a:hover { background: rgba(255,255,255,0.35); color: white; }
    .nav-pills .active { background: white; color: #0d47a1; }
    /* Hero */
    .hero {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        border-radius: 16px;
        padding: 2.5rem;
        margin-bottom: 2rem;
        text-align: center;
        border: 1px solid #90caf9;
    }
    .hero .hero-text { text-align:center; }
    .hero .hero-buttons { display:flex; gap:0.75rem; justify-content:center; align-items:center; margin: 0.75rem 0; }
    .hero h2 { color: #0d47a1; margin-bottom: 0.5rem; }
    .hero p { color: #1565c0; font-size: 1.05rem; max-width: 700px; margin: 0 auto 1rem; }
    .hero-img {
        width: 100%;
        max-width: 900px;
        height: 280px;
        object-fit: cover;
        border-radius: 12px;
        margin-top: 1rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.12);
    }
    /* Cards */
    .dept-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border: 1px solid #e3f2fd;
        transition: transform 0.2s, box-shadow 0.2s;
        height: 100%;
        text-align: center;
    }
    .dept-card:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(0,0,0,0.12); }
    .dept-card h4 { color: #0d47a1; margin-bottom: 0.5rem; }
    .dept-card p { color: #37474f; font-size: 0.9rem; margin: 0; }
    .dept-icon { font-size: 2.5rem; margin-bottom: 0.5rem; }
    .btn-outline { display:inline-block; padding:0.5rem 1rem; border:1px solid #0d47a1; border-radius:8px; color:#0d47a1; text-decoration:none; margin-top:0.75rem; }
    .btn-outline:hover { background:#0d47a1; color:#fff; }
    /* Risk badges */
    .risk-high { background: #ffebee; color: #c62828; padding: 0.2rem 0.5rem; border-radius: 6px; font-weight: 600; }
    .risk-medium { background: #fff3e0; color: #e65100; padding: 0.2rem 0.5rem; border-radius: 6px; }
    .risk-low { background: #e8f5e9; color: #2e7d32; padding: 0.2rem 0.5rem; border-radius: 6px; }
    .risk-minimal { background: #f5f5f5; color: #616161; padding: 0.2rem 0.5rem; border-radius: 6px; }
    /* Form card */
    .form-card {
        background: #fafafa;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #e0e0e0;
        margin-bottom: 1.5rem;
    }
    .results-section { margin-top: 2rem; }
    /* Footer */
    .footer {
        margin-top: 3rem;
        padding: 1.5rem 0;
        border-top: 1px solid #e0e0e0;
        color: #616161;
        font-size: 0.85rem;
        text-align: center;
    }
    /* Hide Streamlit branding for cleaner look */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    /* Section headers */
    .section-header {
        background: linear-gradient(135deg, #0d47a1 0%, #1976d2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .section-header h3 { margin: 0; color: white; }
    /* Department image styling */
    .dept-feature-image {
        width: 100%;
        height: 180px;
        object-fit: cover;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    /* Stats cards */
    .stat-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border: 1px solid #e3f2fd;
    }
    .stat-card h3 { color: #0d47a1; font-size: 2rem; margin-bottom: 0.5rem; }
    .stat-card p { color: #616161; font-size: 0.95rem; margin: 0; }
    .side-img {
        width: 100%;
        height: 180px;
        object-fit: cover;
        border-radius: 8px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border: 1px solid #e3f2fd;
    }
    .stButton > button {
        background: linear-gradient(135deg, #1565c0 0%, #1976d2 100%) !important;
        color: #fff !important;
        border: 0 !important;
        border-radius: 8px !important;
        padding: 0.6rem 1rem !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 12px rgba(13,71,161,0.2) !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #0d47a1 0%, #1565c0 100%) !important;
    }
    /* Additional dashboard styles */
    .logo-area { display:flex; align-items:center; gap:0.75rem; }
    .logo-icon { font-size:2rem; }
    .hospital-name h1 { margin:0; font-size:1.6rem; }
    .hospital-name p { margin:0; opacity:0.9; font-size:0.9rem; }
    .hero { background:#eaf4ff; border-radius:16px; padding:1.5rem; margin-bottom:2rem; border:1px solid #90caf9; display:grid; grid-template-columns:1.2fr 1fr; gap:1rem; align-items:center; }
    .hero h2 { color:#0d47a1; margin-bottom:0.5rem; }
    .hero p { color:#1565c0; font-size:1.05rem; margin:0.5rem 0 1rem 0; }
    .hero-image img { width:100%; height:260px; object-fit:cover; border-radius:12px; box-shadow:0 8px 24px rgba(0,0,0,0.12); }
    .hero-buttons { display:flex; gap:0.5rem; }
    .btn-primary, .btn-secondary, .btn-outline { display:inline-block; padding:0.6rem 1rem; border-radius:8px; border:1px solid transparent; cursor:pointer; text-decoration:none; }
    .btn-primary { background:#1565c0; color:#fff !important; border-color:#1565c0; }
    .btn-primary:link, .btn-primary:visited { color:#fff !important; text-decoration:none; }
    .btn-primary:hover { background:#0d47a1; }
    .btn-secondary { background:#fff; color:#1565c0; border-color:#90caf9; }
    .btn-secondary:hover { background:#e3f2fd; }
    .btn-outline { background:#fff; color:#1565c0; border-color:#bbdefb; }
    .btn-outline:hover { background:#e3f2fd; }
    .hero-chips { display:flex; gap:0.5rem; flex-wrap:wrap; margin-top:0.5rem; }
    .chip { background:#fff; color:#0d47a1; border:1px solid #90caf9; padding:0.25rem 0.6rem; border-radius:999px; font-weight:600; font-size:0.85rem; }
    .slideshow { position:relative; width:100%; height:260px; border-radius:12px; overflow:hidden; box-shadow:0 8px 24px rgba(0,0,0,0.12); }
    .slideshow .slide { position:absolute; top:0; left:0; width:100%; height:100%; object-fit:cover; opacity:0; animation:fadeSlide 8s linear infinite; will-change: opacity; background:#eaf4ff; }
    .slideshow .s1 { animation-delay:0s; }
    .slideshow .s2 { animation-delay:2s; }
    .slideshow .s3 { animation-delay:4s; }
    .slideshow .s4 { animation-delay:6s; }
    @keyframes fadeSlide {
      0% { opacity:0; }
      8% { opacity:1; }
      30% { opacity:1; }
      37% { opacity:0; }
      100% { opacity:0; }
    }
    .about-image .slideshow, .tech-image .slideshow { height:220px; }
    .slideshow video.slide { object-fit:cover; width:100%; height:100%; }
    .project-video { margin: 0.5rem 0 1.5rem 0; }
    .project-video video { width:100%; height:360px; border-radius:12px; box-shadow:0 8px 24px rgba(0,0,0,0.12); border:1px solid #e3f2fd; object-fit:cover; }
    .project-video iframe { width:100%; height:360px; border:0; border-radius:12px; box-shadow:0 8px 24px rgba(0,0,0,0.12); border:1px solid #e3f2fd; }
    .dept-badge { display:inline-block; background:#e3f2fd; color:#0d47a1; padding:0.2rem 0.5rem; border-radius:6px; margin:0.25rem 0 0.5rem 0; font-weight:600; }
    .dept-grid { display:grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap:1rem; margin:0.5rem 0 1.5rem 0; }
    .stats-grid { display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap:1rem; margin:1rem 0 2rem 0; }
    .about-section, .tech-section { display:grid; grid-template-columns: 1fr 1fr; gap:1rem; align-items:center; margin: 1rem 0 2rem 0; }
</style>
"""
SECURE_REPORT_PAGE = "Secure Patient Report"
st.markdown(HOSPITAL_CSS, unsafe_allow_html=True)

DEPARTMENTS = [
    "Cardiology",
    "Gastroenterology",
    "Oncology",
    "Endocrinology",
    "Neurology",
    "Pulmonology",
]
CROSS_DISEASE_PAGE = "Combined Clinical Categories"
MONGO_PAGE = "Mongo DB"

# Hero image (professional hospital / medical)
HERO_IMAGE_URL = "https://images.pexels.com/photos/4386467/pexels-photo-4386467.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2"
DEPT_IMAGES = {
    "Cardiology": "https://images.unsplash.com/photo-1559757148-5c350d0d3c56?w=400&q=80",
    "Gastroenterology": "https://images.unsplash.com/photo-1579684385127-1ef15d508118?w=400&q=80",
    "Oncology": "https://images.unsplash.com/photo-1579154209650-2c0b2b3c8b8a?w=400&q=80",
    "Endocrinology": "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?w=400&q=80",
    "Neurology": "https://images.unsplash.com/photo-1559757175-5700dde675bc?w=400&q=80",
    "Pulmonology": "https://images.unsplash.com/photo-1526256262350-7da7584cf5eb?w=400&q=80",
}

# Feature images for different sections
FEATURE_IMAGES = {
    "ai_diagnosis": "https://images.pexels.com/photos/8376227/pexels-photo-8376227.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2",
    "team": "https://images.pexels.com/photos/5214993/pexels-photo-5214993.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2",
    "technology": "https://images.pexels.com/photos/7088530/pexels-photo-7088530.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2",
    "care": "https://images.pexels.com/photos/48604/pexels-photo-48604.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2",
    "lab": "https://images.pexels.com/photos/356040/pexels-photo-356040.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2",
    "devices": "https://images.pexels.com/photos/4031818/pexels-photo-4031818.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2",
    "clinic": "https://images.pexels.com/photos/4226219/pexels-photo-4226219.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2",
    "research": "https://images.pexels.com/photos/5726791/pexels-photo-5726791.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2",
}

# Default project overview video (Google Drive view link; will stream via direct URL)
OVERVIEW_DEFAULT_URL = "https://drive.google.com/file/d/1REqfN_FdkRW5JkqDYY743KxVU-oraSiB/view?usp=drive_link"

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

def _resolve_image_local(key: str, remote_url: str) -> str:
    for ext in ("png", "jpg", "jpeg", "webp"):
        p = ASSETS_DIR / f"{key}.{ext}"
        if p.exists():
            return str(p)
    return remote_url

def get_feature_img(key: str) -> str:
    return _resolve_image_local(key, FEATURE_IMAGES.get(key, ""))

def get_hero_img() -> str:
    return _resolve_image_local("hero", HERO_IMAGE_URL)

def get_feature_video(key: str) -> str:
    for ext in ("mp4", "webm", "ogv"):
        p = ASSETS_DIR / f"{key}.{ext}"
        if p.exists():
            return str(p)
    return ""

def _to_data_uri(path_str: str) -> str:
    try:
        p = Path(path_str)
        if p.exists() and p.is_file():
            mime, _ = mimetypes.guess_type(p.name)
            if not mime:
                ext = p.suffix.lower()
                mime = {
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".png": "image/png",
                    ".webp": "image/webp",
                    ".gif": "image/gif",
                    ".mp4": "video/mp4",
                    ".webm": "video/webm",
                    ".ogv": "video/ogg",
                }.get(ext, "application/octet-stream")
            b = p.read_bytes()
            b64 = base64.b64encode(b).decode("ascii")
            return f"data:{mime};base64,{b64}"
    except Exception:
        pass
    return path_str

def _resolve_html_src(src: str) -> str:
    if isinstance(src, str) and (src.startswith("data:") or src.startswith("http://") or src.startswith("https://")):
        return src
    data_uri = _to_data_uri(src)
    if data_uri != src:
        return data_uri
    # Neutral SVG placeholder if everything fails
    return "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='400' height='300' viewBox='0 0 400 300'%3E%3Crect width='400' height='300' fill='%23e0e0e0'/%3E%3Ctext x='50%25' y='50%25' dominant-baseline='middle' text-anchor='middle' font-family='Arial' font-size='16' fill='%23333'%3EImage unavailable%3C/text%3E%3C/svg%3E"

def _normalize_sources(srcs: list[str], fallback: str) -> list[str]:
    out: list[str] = []
    for s in srcs:
        if not s:
            out.append(fallback)
        else:
            out.append(s)
    while len(out) < 4:
        out.append(fallback)
    return out[:4]

def _drive_preview_url(url: str) -> str:
    try:
        if "drive.google.com" in url:
            m = re.search(r"/d/([^/]+)/", url)
            tmatch = re.search(r"[?&]t=(\d+)", url)
            if m:
                fid = m.group(1)
                # Request autoplay+loop+mute for preview; append start time hint if provided
                preview = f"https://drive.google.com/file/d/{fid}/preview?autoplay=1&loop=1&mute=0"
                if tmatch:
                    # Append fragment to hint a start time; preview may or may not honor it
                    preview = f"{preview}#t={tmatch.group(1)}"
                return preview
    except Exception:
        pass
    return ""

def _drive_direct_url(url: str) -> str:
    """Build a direct streaming URL for small/medium Drive files."""
    try:
        if "drive.google.com" in url:
            m = re.search(r"/d/([^/]+)/", url)
            if m:
                fid = m.group(1)
                return f"https://drive.google.com/uc?export=download&id={fid}"
    except Exception:
        pass
    return ""
def render_header():
    st.markdown("""
    <div class="main-header">
        <h1>🏥 Multi-Specialty Hospital</h1>
        <p>Advanced Diagnostic System — 200+ Diseases • Explainable AI • Per-Department Prediction</p>
        <div class="nav-pills">
            <span style="color:rgba(255,255,255,0.8);margin-right:0.5rem;">Navigate:</span>
            <a href="/">Home</a>
        </div>
    </div>
    <p style="margin:-1.5rem 0 0 0;font-size:0.9rem;">Use the <strong>sidebar</strong> to switch between Dashboard and department diagnostics.</p>
    """, unsafe_allow_html=True)


def get_page():
    return st.session_state.get("nav_page", "Dashboard")


def set_page(page: str):
    st.session_state["nav_page"] = page


def build_parameter_form(department: str) -> dict:
    """Render form from param_config and return current patient_data dict."""
    config = get_param_config(department)
    if not config:
        return get_default_patient_data(department)
    defaults = get_default_patient_data(department)
    # Initialize session state for form values if not set
    form_key = f"form_{department}"
    if form_key not in st.session_state:
        st.session_state[form_key] = defaults.copy()
    patient_data = {}
    cols = st.columns(2)
    for i, item in enumerate(config):
        key, label, min_val, max_val, default, step, typ, options = item
        with cols[i % 2]:
            if typ == "select" and options:
                current = st.session_state[form_key].get(key, default)
                opt_vals = list(options.values())
                try:
                    idx = opt_vals.index(current)
                except ValueError:
                    idx = 0
                choice = st.selectbox(
                    label,
                    options=list(options.keys()),
                    index=idx,
                    key=f"param_{department}_{key}",
                )
                patient_data[key] = options[choice]
            else:
                val = st.slider(
                    label,
                    min_value=min_val,
                    max_value=max_val,
                    value=st.session_state[form_key].get(key, default),
                    step=step if isinstance(step, (int, float)) else 1,
                    key=f"param_{department}_{key}",
                )
                patient_data[key] = val
    st.session_state[form_key] = patient_data
    return patient_data

def _render_patient_identity(section_title: str, state_prefix: str) -> dict:
    st.markdown(f"**{section_title}**")
    name = st.text_input("Patient Name", value=st.session_state.get(f"{state_prefix}_name", ""), key=f"{state_prefix}_name")
    addr = st.text_input("Address", value=st.session_state.get(f"{state_prefix}_address", ""), key=f"{state_prefix}_address")
    phone = st.text_input("Phone Number", value=st.session_state.get(f"{state_prefix}_phone", ""), key=f"{state_prefix}_phone")
    email = st.text_input("Mail ID", value=st.session_state.get(f"{state_prefix}_email", ""), key=f"{state_prefix}_email")
    ident = {"name": name.strip(), "address": addr.strip(), "phone": phone.strip(), "email": email.strip().lower()}
    st.session_state[f"{state_prefix}_identity"] = ident
    return ident

def _validate_identity(ident: dict) -> bool:
    n = ident.get("name") or ""
    a = ident.get("address") or ""
    p = ident.get("phone") or ""
    e = ident.get("email") or ""
    if not (n and a and p and e):
        st.error("Fill patient name, address, phone number, and mail ID.")
        return False
    ph = re.sub(r"\D", "", p)
    if len(ph) < 7:
        st.error("Enter a valid phone number.")
        return False
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", e):
        st.error("Enter a valid mail ID.")
        return False
    return True

def _prefill_from_last_event(form_key: str, ident: dict):
    events = find_events_by_contact(email=ident.get("email"), phone=ident.get("phone"), limit=1)
    if events:
        doc = events[0]
        pdict = doc.get("patient_data") or {}
        if isinstance(pdict, dict) and pdict:
            st.session_state[form_key] = pdict
            st.success("Loaded previous patient parameters.")

def render_dashboard():
    """Professional dashboard / landing page with project details and images."""
    hero_img = get_hero_img()
    # Slides with local override support
    hero_s3 = _resolve_image_local("hero3", get_feature_img("clinic"))
    hero_s4 = _resolve_image_local("hero4", get_feature_img("care"))
    hero_imgs = [hero_img, get_feature_img("team"), hero_s3, hero_s4]
    surgery_video = get_feature_video("surgery")
    if not surgery_video:
        surgery_video = "https://videos.pexels.com/video/doctors-performing-surgery-855564.mp4"
    about_imgs = [
        get_feature_img("ai_diagnosis"),
        _resolve_image_local("about2", get_feature_img("lab")),
        _resolve_image_local("about3", get_feature_img("care")),
        _resolve_image_local("about4", get_feature_img("clinic")),
    ]
    tech_imgs = [
        get_feature_img("technology"),
        _resolve_image_local("tech2", get_feature_img("devices")),
        _resolve_image_local("tech3", get_feature_img("research")),
        get_feature_img("lab"),
    ]
    # Build hero slides; use a short video as last slide if provided
    # Normalize and convert to data URIs so they render inside <img>/<video> reliably
    hero_imgs = [_resolve_html_src(s) for s in _normalize_sources(hero_imgs, hero_img)]
    about_imgs = [_resolve_html_src(s) for s in _normalize_sources(about_imgs, get_feature_img("ai_diagnosis"))]
    tech_imgs = [_resolve_html_src(s) for s in _normalize_sources(tech_imgs, get_feature_img("technology"))]
    slides_hero = ""
    for i, src in enumerate(hero_imgs[:3]):  # first 3 images
        slides_hero += f'<img class="slide s{i+1}" src="{src}" alt="slide{i+1}">'
    if surgery_video:
        slides_hero += f'<video class="slide s4" src="{_resolve_html_src(surgery_video)}" autoplay loop playsinline></video>'
    else:
        slides_hero += f'<img class="slide s4" src="{hero_imgs[3]}" alt="slide4">'
    slides_about = "".join([f'<img class="slide s{i+1}" src="{_resolve_html_src(src)}" alt="about{i+1}">' for i, src in enumerate(about_imgs[:4])])
    slides_tech = "".join([f'<img class="slide s{i+1}" src="{_resolve_html_src(src)}" alt="tech{i+1}">' for i, src in enumerate(tech_imgs[:4])])
    combined_count = len(TARGETS_BY_CATEGORY.keys())
    st.markdown(textwrap.dedent("""
    <div class="main-header">
        <div class="logo-area">
            <div class="logo-icon">🏥</div>
            <div class="hospital-name">
                <h1>Multi‑Specialty Hospital</h1>
                <p>Advanced Diagnostic System · Since 2025</p>
            </div>
        </div>
        <div class="nav-pills">
            <a href="/" class="active">Home</a>
            <a href="#departments">Departments</a>
            <a href="#about">For Patients</a>
            <a href="#footer">Contact</a>
        </div>
    </div>
    """), unsafe_allow_html=True)
    st.markdown(textwrap.dedent(f"""
    <div class="hero">
        <div class="hero-text">
            <h2>Welcome to the Future of Diagnosis</h2>
            <p>Evidence‑based, AI‑powered disease prediction across six specialties. Instant, transparent, and always under your control.</p>
            <div class="hero-buttons">
                <a class="btn-primary" href="#departments">Explore Departments</a>
                <a class="btn-secondary" href="#about">Learn More</a>
            </div>
            <div class="hero-chips">
                <span class="chip">200+ Diseases</span>
                <span class="chip">6 Specialties</span>
                <span class="chip">{combined_count} Combined Categories</span>
                <span class="chip">Explainable AI</span>
            </div>
        </div>
        <div class="hero-image">
            <div class="slideshow">
                {slides_hero}
            </div>
        </div>
    </div>
    """), unsafe_allow_html=True)
    # Project overview video section (with robust fallbacks)
    overview_remote = st.session_state.get("overview_url", "")
    any_local_video = ""
    for _ext in ("mp4", "webm", "ogv", "mov", "m4v"):
        vids = list(ASSETS_DIR.glob(f"*.{_ext}"))
        if vids:
            any_local_video = str(vids[0])
            break
    primary_src = overview_remote or get_feature_video("overview") or any_local_video or OVERVIEW_DEFAULT_URL
    fallback_src = "https://videos.pexels.com/video/doctors-performing-surgery-855564.mp4"
    if isinstance(primary_src, str) and "drive.google.com" in primary_src:
        pv = _drive_preview_url(primary_src)
        if pv:
            st.markdown(textwrap.dedent(f"""
            <div class="project-video">
                <iframe src="{pv}" allow="autoplay; fullscreen" allowfullscreen loading="lazy" referrerpolicy="no-referrer" style="width:100%;height:360px;border:0;border-radius:12px;box-shadow:0 8px 24px rgba(0,0,0,0.12);"></iframe>
            </div>
            """), unsafe_allow_html=True)
        else:
            direct = _drive_direct_url(primary_src)
            primary_src = direct or fallback_src
            primary_src = _resolve_html_src(primary_src)
            fallback_src = _resolve_html_src(fallback_src)
            st.markdown(textwrap.dedent(f"""
            <div class="project-video">
                <video id="overviewVideo" data-fallback="{fallback_src}" autoplay muted loop playsinline preload="auto" src="{primary_src}" poster="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='800' height='450'%3E%3Crect width='800' height='450' fill='%23eaf4ff'/%3E%3Ctext x='50%25' y='50%25' dominant-baseline='middle' text-anchor='middle' font-family='Arial' font-size='18' fill='%231565c0'%3ELoading video...%3C/text%3E%3C/svg%3E"></video>
            </div>
            """), unsafe_allow_html=True)
            st.markdown("""
            <script>
            (function(){
              var v = document.getElementById('overviewVideo');
              if(!v) return;
              var fb = v.getAttribute('data-fallback') || '';
              var tried = false;
              try{ v.playbackRate = 0.75; v.muted = true; v.autoplay = true; v.loop = true; }catch(e){}
              var playFn = function(){ try{ v.play(); }catch(e){} };
              v.addEventListener('canplay', function(){ playFn(); }, {once:true});
              setTimeout(playFn, 200);
              v.addEventListener('error', function(){ if(!tried){ tried = true; if(fb){ v.src = fb; v.load(); setTimeout(playFn, 200);} } });
              setTimeout(function(){ if(v.readyState < 2 && !tried){ tried = true; if(fb){ v.src = fb; v.load(); setTimeout(playFn, 200);} } }, 2000);
            })();
            </script>
            """, unsafe_allow_html=True)
    else:
        primary_src = _resolve_html_src(primary_src)
        fallback_src = _resolve_html_src(fallback_src)
        st.markdown(textwrap.dedent(f"""
        <div class="project-video">
            <video id="overviewVideo" data-fallback="{fallback_src}" autoplay muted loop playsinline preload="auto" src="{primary_src}" poster="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='800' height='450'%3E%3Crect width='800' height='450' fill='%23eaf4ff'/%3E%3Ctext x='50%25' y='50%25' dominant-baseline='middle' text-anchor='middle' font-family='Arial' font-size='18' fill='%231565c0'%3ELoading video...%3C/text%3E%3C/svg%3E"></video>
        </div>
        """), unsafe_allow_html=True)
        st.markdown("""
        <script>
        (function(){
          var v = document.getElementById('overviewVideo');
          if(!v) return;
          var fb = v.getAttribute('data-fallback') || '';
          var tried = false;
          try{ v.playbackRate = 0.75; v.muted = true; v.autoplay = true; v.loop = true; }catch(e){}
          var playFn = function(){ try{ v.play(); }catch(e){} };
          v.addEventListener('canplay', function(){ playFn(); }, {once:true});
          setTimeout(playFn, 200);
          v.addEventListener('error', function(){ if(!tried){ tried = true; if(fb){ v.src = fb; v.load(); setTimeout(playFn, 200);} } });
          setTimeout(function(){ if(v.readyState < 2 && !tried){ tried = true; if(fb){ v.src = fb; v.load(); setTimeout(playFn, 200);} } }, 2000);
        })();
        </script>
        """, unsafe_allow_html=True)
    # Ensure audio/video plays at 0.75x speed, loops, and auto-plays
    st.markdown("""
    <script>
    (function(){
      function tweak(el){
        try{
          el.playbackRate = 0.75;
          el.loop = true;
          el.autoplay = true;
          if (el.tagName && (el.tagName.toLowerCase()==='video' || el.tagName.toLowerCase()==='audio')){ el.muted = true; }
          const play = function(){ try{ el.play(); }catch(e){} };
          el.addEventListener('canplay', function(){ play(); }, {once:true});
          setTimeout(play, 150);
        }catch(e){}
      }
      function applyAll(){
        document.querySelectorAll('video,audio').forEach(tweak);
      }
      if (document.readyState === 'loading'){
        document.addEventListener('DOMContentLoaded', applyAll);
      } else {
        applyAll();
      }
      const obs = new MutationObserver(function(){ applyAll(); });
      obs.observe(document.body, {childList: true, subtree: true});
    })();
    </script>
    """, unsafe_allow_html=True)
    st.markdown('<div id="departments"></div>', unsafe_allow_html=True)
    st.markdown("## Our Medical Departments")
    st.markdown("Comprehensive, multi‑specialty diagnostics in one platform.")
    dept_data = [
        ("Cardiology", "❤️", "Heart & cardiovascular system", get_department_disease_count("Cardiology")),
        ("Gastroenterology", "🫀", "Digestive & liver disorders", get_department_disease_count("Gastroenterology")),
        ("Oncology", "🔬", "Cancer detection & risk", get_department_disease_count("Oncology")),
        ("Endocrinology", "💉", "Hormonal & metabolic", get_department_disease_count("Endocrinology")),
        ("Neurology", "🧠", "Nervous system", get_department_disease_count("Neurology")),
        ("Pulmonology", "🌬️", "Respiratory & lung", get_department_disease_count("Pulmonology")),
    ]
    combined_count = len(TARGETS_BY_CATEGORY.keys())
    parts = ['<div class="dept-grid">']
    for name, icon, desc, count in dept_data:
        badge_text = f"{count} conditions"
        parts.append(
            f'<div class="dept-card">'
            f'<div class="dept-icon">{icon}</div>'
            f'<h4>{name}</h4>'
            f'<div class="dept-badge">{badge_text}</div>'
            f'<p>{desc}</p>'
            f'<a class="btn-outline" href="?nav={name}">Open Department</a>'
            f'</div>'
        )
    parts.append(
        f'<div class="dept-card">'
        f'<div class="dept-icon">🔗</div>'
        f'<h4>{CROSS_DISEASE_PAGE}</h4>'
        f'<div class="dept-badge">{combined_count} categories</div>'
        f'<p>Cross‑system combined categories</p>'
        f'<a class="btn-outline" href="?nav={CROSS_DISEASE_PAGE}">Open Combined</a>'
        f'</div>'
    )
    parts.append('</div>')
    st.markdown(''.join(parts), unsafe_allow_html=True)
    st.markdown("""
    <div class="stats-grid">
        <div class="stat-card"><h3>200+</h3><p>Diseases Covered</p></div>
        <div class="stat-card"><h3>6</h3><p>Specialties</p></div>
        <div class="stat-card"><h3>100%</h3><p>Parameter‑Driven</p></div>
        <div class="stat-card"><h3>40+</h3><p>Conditions per Dept</p></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div id="about"></div>', unsafe_allow_html=True)
    st.markdown(textwrap.dedent(f"""
    <div class="about-section">
        <div class="about-text">
            <h3>About Our Diagnostic System</h3>
            <p>Developed in collaboration with leading clinicians, our platform provides rapid, evidence‑based disease predictions. Each result includes the criteria met, suggested tests, and specialist recommendations.</p>
            <ul class="feature-list">
                <li>Individual disease prediction by adjusting parameters</li>
                <li>Explainable AI (XAI) for every condition</li>
                <li>No training‑data statistics – only medical criteria</li>
                <li>Integrated with electronic health record workflows</li>
            </ul>
        </div>
        <div class="about-image">
            <div class="slideshow">
                {slides_about}
            </div>
        </div>
    </div>
    """), unsafe_allow_html=True)
    st.markdown(textwrap.dedent(f"""
    <div class="tech-section">
        <div class="tech-image">
            <div class="slideshow">
                {slides_tech}
            </div>
        </div>
        <div class="tech-text">
            <h3>Technology & Innovation</h3>
            <p>Our system leverages state‑of‑the‑art machine learning combined with extensive medical knowledge bases. We continuously validate and update our criteria to reflect the latest clinical guidelines.</p>
            <p>All predictions are computed in real‑time, ensuring that you always have the most current assessment based on the parameters you enter.</p>
        </div>
    </div>
    """), unsafe_allow_html=True)
    st.info("⚕️ **Clinical Disclaimer**: This system is designed for clinical support purposes only. It is not a substitute for professional medical diagnosis, treatment, or advice. Always consult with qualified healthcare providers for medical decisions.")
    st.markdown("""
    <div class="footer" id="footer">
        <div class="footer-links">
            <a href="#">Privacy Policy</a>
            <a href="#">Terms of Use</a>
            <a href="#">Contact Us</a>
            <a href="#">Careers</a>
        </div>
    </div>
    """, unsafe_allow_html=True)
    return
    # Hero section
    st.markdown("""
    <div class="hero">
        <h2>Welcome to Our Advanced Multi-Specialty Diagnostic System</h2>
        <p>Evidence-based disease prediction across six departments with individual risk assessment and explainable AI for every condition.</p>
    </div>
    """, unsafe_allow_html=True)
    st.image(get_hero_img(), use_container_width=True)
    
    st.markdown("---")
    
    # About section with image
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("About This System")
        st.markdown("""
        The **Multi-Specialty Hospital Diagnostic System** is an advanced clinical support platform designed to assist healthcare professionals in identifying potential conditions across multiple medical specialties.
        
        ### Key Features
        
        🎯 **Individual Disease Prediction**
        - Enter or adjust clinical parameters for any department
        - Receive predictions for 40–50 conditions in that category
        - Risk levels: High, Medium, Low, and Minimal
        
        🔬 **Evidence-Based Approach**
        - Results based solely on patient parameters
        - Evidence-based medical criteria for each disease
        - No reliance on training-data statistics
        
        📊 **Full Transparency**
        - Every prediction includes criteria met
        - Suggested diagnostic tests
        - Specialist referral recommendations
        
        🤖 **Explainable AI (XAI)**
        - Understand which factors contributed to predictions
        - Feature importance visualization
        - Medical rationale for each prediction
        """)
    with col2:
        st.image(get_feature_img("ai_diagnosis"), caption="AI-Powered Diagnosis", use_container_width=True)
        st.image(get_feature_img("care"), caption="Patient Care", use_container_width=True)
        st.image(get_feature_img("lab"), caption="Diagnostics Laboratory", use_container_width=True)
        st.image(get_feature_img("clinic"), caption="Clinical Services", use_container_width=True)
    
    st.markdown("---")
    
    # Departments section
    st.subheader("Our Medical Departments")
    st.markdown("Our system covers six comprehensive medical specialties, each with specialized diagnostic capabilities.")
    dept_cols = st.columns(3)
    for i, dept in enumerate(DEPARTMENTS):
        with dept_cols[i % 3]:
            count = get_department_disease_count(dept)
            icon = (
                "❤️" if dept == "Cardiology"
                else "🫀" if dept == "Gastroenterology"
                else "🔬" if dept == "Oncology"
                else "💉" if dept == "Endocrinology"
                else "🧠" if dept == "Neurology"
                else "🌬️"
            )
            st.markdown(f"""
            <div class="dept-card">
                <div class="dept-icon">{icon}</div>
                <h4>{dept}</h4>
                <p><strong>{count}</strong> conditions evaluated</p>
                <p style="margin-top:0.5rem;"><small>Open diagnostic page to begin</small></p>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"Open {dept}", key=f"open_{dept}", use_container_width=True):
                st.session_state["nav_page"] = dept
                st.rerun()
    
    st.markdown("---")
    
    # Statistics section
    st.subheader("System Capabilities")
    stat_cols = st.columns(4)
    with stat_cols[0]:
        st.markdown("""
        <div class="stat-card">
            <h3>200+</h3>
            <p>Diseases Covered</p>
        </div>
        """, unsafe_allow_html=True)
    with stat_cols[1]:
        st.markdown("""
        <div class="stat-card">
            <h3>6</h3>
            <p>Specialty Departments</p>
        </div>
        """, unsafe_allow_html=True)
    with stat_cols[2]:
        st.markdown("""
        <div class="stat-card">
            <h3>100%</h3>
            <p>Parameter-Driven</p>
        </div>
        """, unsafe_allow_html=True)
    with stat_cols[3]:
        st.markdown("""
        <div class="stat-card">
            <h3>40+</h3>
            <p>Conditions Per Dept</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Technology section
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(get_feature_img("technology"), caption="Advanced Technology", use_container_width=True)
        st.image(get_feature_img("devices"), caption="Medical Devices", use_container_width=True)
        st.image(get_feature_img("research"), caption="Clinical Research", use_container_width=True)
    with col2:
        st.subheader("Technology & Methodology")
        st.markdown("""
        Our diagnostic system leverages state-of-the-art machine learning algorithms combined with extensive medical knowledge bases.
        
        ### Data-Driven Insights
        - Models trained on comprehensive medical datasets
        - Parameters matched to actual clinical measurements
        - Continuous improvement through validation
        
        ### Clinical Integration
        - Seamless integration with existing workflows
        - Standardized diagnostic criteria
        - Specialist referral guidance
        
        ### Quality Assurance
        - Regular updates to disease criteria
        - Evidence-based threshold values
        - Transparent methodology
        """)
    
    st.markdown("---")
    
    # Disclaimer
    st.info("⚕️ **Clinical Disclaimer**: This system is designed for clinical support purposes only. It is not a substitute for professional medical diagnosis, treatment, or advice. Always consult with qualified healthcare providers for medical decisions.")
    
    st.markdown("""
    <div class="footer">
        Multi-Specialty Hospital Diagnostic System — For clinical support only. Not a substitute for professional medical diagnosis.
    </div>
    """, unsafe_allow_html=True)


def render_diagnostic_page(department: str):
    """One department: parameter form → Run → individual disease predictions (no training stats)."""
    st.markdown(f"""
    <div class="section-header">
        <h3>🏥 {department} — New Patient Diagnostic</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Department description
    dept_descriptions = {
        "Cardiology": "Heart and cardiovascular system diagnostics including coronary artery disease, heart failure, arrhythmias, and more.",
        "Gastroenterology": "Digestive system diagnostics including liver disease, inflammatory bowel disease, gastritis, and more.",
        "Oncology": "Cancer detection and risk assessment including breast cancer, tumors, and malignant conditions.",
        "Endocrinology": "Hormonal and metabolic diagnostics including diabetes, thyroid disorders, and metabolic syndrome.",
        "Neurology": "Nervous system diagnostics including Parkinson's disease, movement disorders, and neurological conditions.",
        "Pulmonology": "Respiratory system diagnostics including lung cancer, COPD, asthma, and pulmonary conditions.",
    }
    
    st.markdown(f"**{dept_descriptions.get(department, 'Comprehensive diagnostic evaluation.')}**")
    st.markdown(f"_Adjust the parameters below. Predictions are based on {get_department_disease_count(department)} conditions in this department._")
    ident = _render_patient_identity("Patient Information", f"patient_{department}")
    form_key = f"form_{department}"
    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    patient_data = build_parameter_form(department)
    st.markdown('</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 3])
    with col1:
        run = st.button("🔍 Run Prediction", type="primary", use_container_width=True)
    with col2:
        st.markdown("_Click to evaluate conditions based on the parameters above._")
    
    if run:
        if not _validate_identity(ident):
            return
        feature_names = get_feature_names(department)
        with st.spinner("Evaluating conditions..."):
            predictions = predict_all_diseases(patient_data, department, feature_names)
        try:
            top_all = get_top_diseases(predictions, top_k=20, min_probability=0.0)
            risk_counts = {
                "High": len(get_diseases_by_risk(predictions, "High")),
                "Medium": len(get_diseases_by_risk(predictions, "Medium")),
                "Low": len(get_diseases_by_risk(predictions, "Low")),
                "Minimal": len(get_diseases_by_risk(predictions, "Minimal")),
            }
            ti = get_target_info()
            ensure_collection(ti.get("collection","prediction_events"))
            ensure_collection("patients")
            key = compute_patient_key(ident)
            enc = encrypt_identity(ident)
            pid = upsert_patient(ident) or ""
            prev_events = _find_by_contact(email=ident.get("email"), phone=ident.get("phone"), limit=3)
            st.session_state[f"prev_info_{department}"] = {
                "count": len(prev_events),
                "last": (prev_events[0].get("ts") if prev_events else None),
            }
            masked_patient = {}
            for k, v in patient_data.items():
                masked_patient[k] = _mask_value(v)
            ok = save_prediction_event(
                ti.get("collection") or "prediction_results",
                {
                    "kind": "department",
                    "department": department,
                    "patient_key": key,
                    "patient_data": patient_data,
                    "patient_data_preview": masked_patient,
                    "feature_names": feature_names,
                    "top": [
                        {
                            "disease_id": p.get("disease_id"),
                            "disease_name": p.get("disease_name"),
                            "probability": p.get("probability"),
                            "risk_level": p.get("risk_level"),
                        }
                        for p in top_all
                    ],
                    "risk_counts": risk_counts,
                    "total_evaluated": len(predictions),
                },
            )
            # Store write status in session state before rerun
            st.session_state["db_write_status"] = {
                "ok": bool(ok), 
                "error": get_last_error() if not ok else None, 
                "db": ti.get("db"), 
                "collection": ti.get("collection") or "Events"
            }
            if ok:
                set_event_identity_cipher(ok, key, ident, ti.get("collection"))
                dek = compute_event_key(ok, key)
                # Store decryption key and event ID in session state to show after rerun
                st.session_state["last_dek"] = dek
                st.session_state["last_ev_id"] = ok
        except Exception as e:
            st.session_state["db_write_status"] = {"ok": False, "error": str(e)}
        
        st.session_state[f"last_predictions_{department}"] = predictions
        st.session_state[f"last_patient_{department}"] = patient_data
        st.session_state[f"last_features_{department}"] = feature_names
        st.rerun()
    
    # Show results if we have them (from last run)
    pred_key = f"last_predictions_{department}"
    if pred_key in st.session_state:
        st.markdown("---")
        st.subheader("📊 Prediction Results")
        predictions = st.session_state[pred_key]
        patient_data = st.session_state.get(f"last_patient_{department}", {})
        feature_names = st.session_state.get(f"last_features_{department}", [])
        ident = st.session_state.get(f"patient_{department}_identity", {})
        enc = encrypt_identity(ident)
        prev = st.session_state.get(f"prev_info_{department}", {})
        st.markdown("### Patient")
        st.markdown(f"- Name: {enc.get('name_enc','')[:16]}…")
        st.markdown(f"- Address: {('' if not ident.get('address') else '•••')}")
        st.markdown(f"- Phone: {enc.get('phone_enc','')[:16]}…")
        st.markdown(f"- Mail ID: {enc.get('email_enc','')[:16]}…")
        if isinstance(prev, dict) and prev.get("count", 0) > 0:
            st.info(f"Returning patient — {prev.get('count')} previous visit(s).")
        
        # Get top diseases
        top = get_top_diseases(predictions, top_k=20, min_probability=0.05)
        
        if not top:
            st.info("No conditions above 5% probability for the current parameters. Adjust values and run again.")
        else:
            # Risk metrics
            high = get_diseases_by_risk(predictions, "High")
            medium = get_diseases_by_risk(predictions, "Medium")
            low = get_diseases_by_risk(predictions, "Low")
            minimal = get_diseases_by_risk(predictions, "Minimal")
            
            metric_cols = st.columns(5)
            metric_cols[0].metric("🔴 High Risk", len(high))
            metric_cols[1].metric("🟠 Medium Risk", len(medium))
            metric_cols[2].metric("🟢 Low Risk", len(low))
            metric_cols[3].metric("⚪ Minimal Risk", len(minimal))
            metric_cols[4].metric("📋 Total Evaluated", len(predictions))
            
            # Visualization
            st.markdown("### Top Conditions by Probability")
            # Show ALL diseases for all departments
            all_items = [
                {"Disease": v.get("disease_name", k), "Probability": float(v.get("probability", 0.0))}
                for k, v in predictions.items()
            ]
            all_items.sort(key=lambda x: x["Probability"], reverse=True)
            comp_df = pd.DataFrame(all_items)
            dyn_height = max(420, min(900, 26 * max(1, len(comp_df))))
            fig = px.bar(
                comp_df,
                x="Disease",
                y="Probability",
                color="Probability",
                color_continuous_scale=["#90caf9", "#42a5f5", "#1565c0"],
            )
            fig.update_layout(
                xaxis_tickangle=-45,
                height=dyn_height,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Clinical recommendations summary (aggregated)
            st.markdown("### 🩺 Clinical Recommendations")
            rec_tests, rec_specs = [], []
            # Aggregate from higher-risk conditions for clinical relevance
            for k, v in sorted(predictions.items(), key=lambda kv: kv[1].get("probability", 0.0), reverse=True):
                if v.get("risk_level") in ("High", "Medium"):
                    rec_tests.extend(v.get("diagnostic_tests", [])[:3])
                    rec_specs.extend(v.get("specialists", [])[:2])
            # Fallback: if none high/medium, include top few
            if not rec_tests and not rec_specs:
                for p in top[:10]:
                    rec_tests.extend(p.get("diagnostic_tests", [])[:3])
                    rec_specs.extend(p.get("specialists", [])[:2])
            rec_tests = list(dict.fromkeys(rec_tests))
            rec_specs = list(dict.fromkeys(rec_specs))
            st.markdown(f"- Priority Tests: {', '.join(rec_tests) if rec_tests else 'Review condition-specific tests below.'}")
            st.markdown(f"- Consult Specialists: {', '.join(rec_specs) if rec_specs else 'Review specialist suggestions below.'}")
            
            # Disease list
            st.markdown("### Detailed Condition List")
            search = st.text_input("🔍 Search condition", key=f"search_{department}")
            risk_default = ["High", "Medium"] if department != "Cardiology" else ["High", "Medium", "Low", "Minimal"]
            risk_f = st.multiselect(
                "Filter by risk level", 
                ["High", "Medium", "Low", "Minimal"], 
                default=risk_default, 
                key=f"risk_{department}"
            )
            per_page = 10
            if department == "Cardiology":
                # Include ALL diseases for Cardiology (no probability threshold)
                all_list = [
                    {**v, "disease_id": k}
                    for k, v in predictions.items()
                    if (not search or search.lower() in v.get("disease_name", "").lower())
                    and v.get("risk_level") in risk_f
                ]
            else:
                all_list = [
                    {**v, "disease_id": k}
                    for k, v in predictions.items()
                    if (not search or search.lower() in v.get("disease_name", "").lower())
                    and v.get("risk_level") in risk_f
                    and v["probability"] >= 0.05
                ]
            all_list.sort(key=lambda x: x["probability"], reverse=True)
            total = len(all_list)
            
            if total == 0:
                st.info("No conditions match your search and filter criteria.")
            else:
                page = st.number_input("Page", min_value=1, max_value=max(1, (total + per_page - 1) // per_page), 
                                      value=1, key=f"page_{department}")
                start = (page - 1) * per_page
                for p in all_list[start : start + per_page]:
                    risk_emoji = "🔴" if p['risk_level'] == "High" else "🟠" if p['risk_level'] == "Medium" else "🟢" if p['risk_level'] == "Low" else "⚪"
                    with st.expander(f"{risk_emoji} {p['disease_name']} — {p['probability']:.1%}", expanded=False):
                        st.markdown(f"**Risk Level:** {p['risk_level']}")
                        st.markdown(p["explanation"])
                        st.markdown("---")
                        col_info1, col_info2, col_info3 = st.columns(3)
                        col_info1.caption(f"**Criteria Met:**\n{', '.join(p.get('criteria_met', [])[:8])}")
                        col_info2.caption(f"**Suggested Tests:**\n{', '.join(p.get('diagnostic_tests', [])[:5])}")
                        col_info3.caption(f"**Specialists:**\n{', '.join(p.get('specialists', [])[:3])}")
                        st.markdown("### Clinical Recommendations")
                        tests = ', '.join(p.get('diagnostic_tests', [])[:5]) or 'Discuss appropriate diagnostic testing with the clinical team.'
                        specs = ', '.join(p.get('specialists', [])[:3]) or 'Refer to appropriate specialist based on symptoms and risk.'
                        st.markdown(f"- Prioritize: {tests}")
                        st.markdown(f"- Consult: {specs}")
            
            # XAI section
            st.markdown("---")
            st.subheader("🤖 Explainable AI (XAI)")
            st.markdown("Understand why the model predicts certain conditions based on the input parameters.")
            
            # Get diseases with probability >= 5%
            disease_options = [k for k, v in predictions.items() if v["probability"] >= 0.05]
            if disease_options:
                sel = st.selectbox(
                    "Select a condition to analyze:",
                    options=disease_options,
                    format_func=lambda k: f"{predictions[k]['disease_name']} ({predictions[k]['probability']:.1%})",
                    key=f"xai_{department}",
                )
                if sel:
                    p = predictions[sel]
                    xai = generate_disease_explanation_xai(
                        p["disease_name"], patient_data, feature_names, department,
                        p["probability"], p.get("criteria_met", []),
                    )
                    
                    st.markdown(f"**Medical Rationale for {p['disease_name']}:**")
                    st.markdown(xai["medical_rationale"])
                    
                    imp = xai["feature_importance"]
                    st.markdown("**Feature Importance:**")
                    if not imp:
                        fallback_items = [(k, abs(float(v))) for k, v in patient_data.items() if isinstance(v, (int, float))]
                        imp = dict(sorted(fallback_items, key=lambda x: -x[1])[:8])
                    imp_df = pd.DataFrame(list(imp.items()), columns=["Feature", "Importance"])
                    imp_df["Importance"] = pd.to_numeric(imp_df["Importance"], errors="coerce")
                    imp_df = imp_df.dropna()
                    imp_df = imp_df.sort_values("Importance", ascending=True)
                    if not imp_df.empty:
                        st.bar_chart(imp_df.set_index("Feature"))
                    else:
                        st.info("Feature importance not available for this condition.")
            else:
                st.info("No conditions above 5% probability to analyze.")
        
        st.markdown("""
        <div class="footer">
            Results are based only on the parameters you entered. No training or historical patient data is used.
        </div>
        """, unsafe_allow_html=True)


def _get_combined_defaults_cml():
    merged = get_default_patient_data("Cardiology").copy()
    for k, v in get_default_patient_data("Gastroenterology").items():
        if k in ("Age", "Gender"):
            continue
        merged["liver_" + k] = v
    for k, v in get_default_patient_data("Endocrinology").items():
        if k == "Age":
            continue
        merged["dm_" + k] = v
    return merged


def _get_combined_defaults_resp_met():
    merged = get_default_patient_data("Pulmonology").copy()
    # Add heart (prefixed)
    for k, v in get_default_patient_data("Cardiology").items():
        merged["heart_" + k] = v
    # Add diabetes (prefixed)
    for k, v in get_default_patient_data("Endocrinology").items():
        if k == "Age":
            continue
        merged["dm_" + k] = v
    return merged


def _get_combined_defaults_cardio_resp():
    merged = get_default_patient_data("Cardiology").copy()
    for k, v in get_default_patient_data("Pulmonology").items():
        merged["lung_" + k] = v
    return merged


def _get_combined_defaults_cardio_met():
    merged = get_default_patient_data("Cardiology").copy()
    for k, v in get_default_patient_data("Endocrinology").items():
        if k == "Age":
            continue
        merged["dm_" + k] = v
    return merged


def _get_combined_defaults_cardio_liver():
    merged = get_default_patient_data("Cardiology").copy()
    for k, v in get_default_patient_data("Gastroenterology").items():
        if k in ("Age", "Gender"):
            continue
        merged["liver_" + k] = v
    return merged


def _get_combined_defaults_cardio_resp_liver():
    merged = get_default_patient_data("Cardiology").copy()
    for k, v in get_default_patient_data("Pulmonology").items():
        merged["lung_" + k] = v
    for k, v in get_default_patient_data("Gastroenterology").items():
        if k in ("Age", "Gender"):
            continue
        merged["liver_" + k] = v
    return merged


def _get_combined_defaults_all_systems():
    merged = get_default_patient_data("Cardiology").copy()
    for k, v in get_default_patient_data("Pulmonology").items():
        merged["lung_" + k] = v
    for k, v in get_default_patient_data("Gastroenterology").items():
        if k in ("Age", "Gender"):
            continue
        merged["liver_" + k] = v
    for k, v in get_default_patient_data("Endocrinology").items():
        if k == "Age":
            continue
        merged["dm_" + k] = v
    return merged


def _get_combined_defaults_resp_liver():
    merged = get_default_patient_data("Pulmonology").copy()
    for k, v in get_default_patient_data("Gastroenterology").items():
        if k in ("Age", "Gender"):
            continue
        merged["liver_" + k] = v
    return merged


def _get_combined_defaults_resp_diabetes():
    merged = get_default_patient_data("Pulmonology").copy()
    for k, v in get_default_patient_data("Endocrinology").items():
        if k == "Age":
            continue
        merged["dm_" + k] = v
    return merged


def _get_combined_defaults_liver_met():
    merged = get_default_patient_data("Gastroenterology").copy()
    for k, v in get_default_patient_data("Endocrinology").items():
        if k == "Age":
            continue
        merged["dm_" + k] = v
    return merged


def _get_combined_defaults_resp_liver_met():
    merged = get_default_patient_data("Pulmonology").copy()
    for k, v in get_default_patient_data("Gastroenterology").items():
        if k in ("Age", "Gender"):
            continue
        merged["liver_" + k] = v
    for k, v in get_default_patient_data("Endocrinology").items():
        if k == "Age":
            continue
        merged["dm_" + k] = v
    return merged


def _build_combined_form(category_code: str) -> dict:
    """
    Build parameter form for a combined category using department param configs.
    Returns patient_data dict with keys matching trained feature names.
    """
    if category_code == "cml":
        sections = [
            ("Cardiology", "", get_param_config("Cardiology")),
            ("Gastroenterology", "liver_", get_param_config("Gastroenterology")),
            ("Endocrinology", "dm_", get_param_config("Endocrinology")),
        ]
        defaults = _get_combined_defaults_cml()
    elif category_code == "resp_met":
        sections = [
            ("Pulmonology", "", get_param_config("Pulmonology")),
            ("Cardiology", "heart_", get_param_config("Cardiology")),
            ("Endocrinology", "dm_", get_param_config("Endocrinology")),
        ]
        defaults = _get_combined_defaults_resp_met()
    elif category_code == "cardio_resp":
        sections = [
            ("Cardiology", "", get_param_config("Cardiology")),
            ("Pulmonology", "lung_", get_param_config("Pulmonology")),
        ]
        defaults = _get_combined_defaults_cardio_resp()
    elif category_code == "cardio_met":
        sections = [
            ("Cardiology", "", get_param_config("Cardiology")),
            ("Endocrinology", "dm_", get_param_config("Endocrinology")),
        ]
        defaults = _get_combined_defaults_cardio_met()
    elif category_code == "cardio_liver":
        sections = [
            ("Cardiology", "", get_param_config("Cardiology")),
            ("Gastroenterology", "liver_", get_param_config("Gastroenterology")),
        ]
        defaults = _get_combined_defaults_cardio_liver()
    elif category_code == "cardio_resp_liver":
        sections = [
            ("Cardiology", "", get_param_config("Cardiology")),
            ("Pulmonology", "lung_", get_param_config("Pulmonology")),
            ("Gastroenterology", "liver_", get_param_config("Gastroenterology")),
        ]
        defaults = _get_combined_defaults_cardio_resp_liver()
    elif category_code == "crml_all":
        sections = [
            ("Cardiology", "", get_param_config("Cardiology")),
            ("Pulmonology", "lung_", get_param_config("Pulmonology")),
            ("Gastroenterology", "liver_", get_param_config("Gastroenterology")),
            ("Endocrinology", "dm_", get_param_config("Endocrinology")),
        ]
        defaults = _get_combined_defaults_all_systems()
    elif category_code == "resp_liver":
        sections = [
            ("Pulmonology", "", get_param_config("Pulmonology")),
            ("Gastroenterology", "liver_", get_param_config("Gastroenterology")),
        ]
        defaults = _get_combined_defaults_resp_liver()
    elif category_code == "resp_diabetes":
        sections = [
            ("Pulmonology", "", get_param_config("Pulmonology")),
            ("Endocrinology", "dm_", get_param_config("Endocrinology")),
        ]
        defaults = _get_combined_defaults_resp_diabetes()
    elif category_code == "liver_met":
        sections = [
            ("Gastroenterology", "", get_param_config("Gastroenterology")),
            ("Endocrinology", "dm_", get_param_config("Endocrinology")),
        ]
        defaults = _get_combined_defaults_liver_met()
    elif category_code == "resp_liver_met":
        sections = [
            ("Pulmonology", "", get_param_config("Pulmonology")),
            ("Gastroenterology", "liver_", get_param_config("Gastroenterology")),
            ("Endocrinology", "dm_", get_param_config("Endocrinology")),
        ]
        defaults = _get_combined_defaults_resp_liver_met()
    else:
        return {}
    form_key = f"combined_form_{category_code}"
    if form_key not in st.session_state:
        st.session_state[form_key] = defaults.copy()
    patient_data = {}
    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    cols = st.columns(2)
    idx = 0
    for _dept, prefix, config in sections:
        for item in config:
            key, label, min_val, max_val, default, step, typ, options = item
            effective_key = f"{prefix}{key}" if prefix else key
            if prefix and key.lower() in ("age", "sex", "gender"):
                continue
            with cols[idx % 2]:
                if typ == "select" and options:
                    current = st.session_state[form_key].get(effective_key, default)
                    opt_vals = list(options.values())
                    try:
                        sel_index = opt_vals.index(current)
                    except ValueError:
                        sel_index = 0
                    choice = st.selectbox(
                        label,
                        options=list(options.keys()),
                        index=sel_index,
                        key=f"{form_key}_{effective_key}",
                    )
                    patient_data[effective_key] = options[choice]
                else:
                    val = st.slider(
                        label,
                        min_value=min_val,
                        max_value=max_val,
                        value=st.session_state[form_key].get(effective_key, default),
                        step=step if isinstance(step, (int, float)) else 1,
                        key=f"{form_key}_{effective_key}",
                    )
                    patient_data[effective_key] = val
            idx += 1
    st.markdown('</div>', unsafe_allow_html=True)
    if "age" in patient_data and "Age" not in patient_data:
        try:
            patient_data["Age"] = float(patient_data["age"])
        except Exception:
            patient_data["Age"] = patient_data["age"]
    if "Age" in patient_data and "age" not in patient_data:
        try:
            patient_data["age"] = float(patient_data["Age"])
        except Exception:
            patient_data["age"] = patient_data["Age"]
    if "sex" in patient_data and "Gender" not in patient_data:
        patient_data["Gender"] = patient_data["sex"]
    if "Gender" in patient_data and "sex" not in patient_data:
        patient_data["sex"] = patient_data["Gender"]
    st.session_state[form_key] = patient_data
    return patient_data


def render_cross_disease_page():
    """Combined clinical categories: Cardio–Metabolic–Liver, Respiratory–Metabolic, Cardio–Respiratory and extended combinations."""
    st.markdown("""
    <div class="section-header">
        <h3>🔗 Combined Clinical Categories</h3>
    </div>
    """, unsafe_allow_html=True)
    # Category selection
    label_to_code = {
        "Cardio–Metabolic–Liver": "cml",
        "Cardio–Metabolic": "cardio_met",
        "Cardio–Liver": "cardio_liver",
        "Respiratory–Metabolic": "resp_met",
        "Cardio–Respiratory": "cardio_resp",
        "Cardio–Respiratory–Liver": "cardio_resp_liver",
        "Cardio–Respiratory–Metabolic–Liver": "crml_all",
        "Respiratory–Liver": "resp_liver",
        "Respiratory–Diabetes": "resp_diabetes",
        "Liver–Metabolic": "liver_met",
        "Respiratory–Liver–Metabolic": "resp_liver_met",
    }
    choice = st.selectbox("Select combined category", list(label_to_code.keys()), index=0, key="combined_category")
    code = label_to_code[choice]
    # Build combined parameter form for selected category
    ident = _render_patient_identity("Patient Information", f"patient_combined_{code}")
    form_key = f"combined_form_{code}"
    patient_data = _build_combined_form(code)
    run = st.button(f"Run {choice} prediction", type="primary", key=f"run_{code}")
    if run:
        if not _validate_identity(ident):
            return
        with st.spinner("Running combined model..."):
            results = predict_combined(code, patient_data)
        st.session_state[f"last_combined_results_{code}"] = results
        try:
            ti = get_target_info()
            ensure_collection(ti.get("collection","prediction_events"))
            ensure_collection("patients")
            key = compute_patient_key(ident)
            enc = encrypt_identity(ident)
            pid = upsert_patient(ident) or ""
            prev_events = _find_by_contact(email=ident.get("email"), phone=ident.get("phone"), limit=3)
            st.session_state[f"prev_info_combined_{code}"] = {
                "count": len(prev_events),
                "last": (prev_events[0].get("ts") if prev_events else None),
            }
            ok = save_prediction_event(
                ti.get("collection") or "prediction_results",
                {
                    "kind": "combined_fused",
                    "category_code": code,
                    "patient_key": key,
                    "patient_identity_enc": enc,
                    "patient_data": patient_data,
                    "targets": list(TARGETS_BY_CATEGORY.get(code, [])),
                    "results": results,
                },
            )
            # Store write status in session state before possible rerun
            st.session_state["db_write_status"] = {
                "ok": bool(ok), 
                "error": get_last_error() if not ok else None, 
                "db": ti.get("db"), 
                "collection": ti.get("collection") or "Events"
            }
            if ok:
                set_event_identity_cipher(ok, key, ident, ti.get("collection"))
                dek = compute_event_key(ok, key)
                # Display will be handled by the sidebar status display in next run or current page
                st.session_state["last_dek"] = dek
                st.session_state["last_ev_id"] = ok
        except Exception as e:
            st.session_state["db_write_status"] = {"ok": False, "error": str(e)}
        # Also run multi-disease predictions for the combined category in one step
        combined_department_label = {
            "cml": "Cardio–Metabolic–Liver",
            "resp_met": "Respiratory–Metabolic",
            "cardio_resp": "Cardio–Respiratory",
            "cardio_met": "Cardio–Metabolic",
            "cardio_liver": "Cardio–Liver",
            "cardio_resp_liver": "Cardio–Respiratory–Liver",
            "crml_all": "Cardio–Respiratory–Metabolic–Liver",
            "resp_liver": "Respiratory–Liver",
            "resp_diabetes": "Respiratory–Diabetes",
            "liver_met": "Liver–Metabolic",
            "resp_liver_met": "Respiratory–Liver–Metabolic",
        }.get(code)
        if combined_department_label:
            feature_names = list(patient_data.keys())
            with st.spinner("Evaluating clinically trusted multi-disease conditions..."):
                predictions = predict_all_diseases(patient_data, combined_department_label, feature_names)
            st.session_state[f"last_combined_multi_{code}"] = predictions
            st.session_state[f"last_combined_multi_patient_{code}"] = patient_data
            st.session_state[f"last_combined_multi_features_{code}"] = feature_names
            try:
                top_all = get_top_diseases(predictions, top_k=30, min_probability=0.0)
                risk_counts = {
                    "High": len(get_diseases_by_risk(predictions, "High")),
                    "Medium": len(get_diseases_by_risk(predictions, "Medium")),
                    "Low": len(get_diseases_by_risk(predictions, "Low")),
                    "Minimal": len(get_diseases_by_risk(predictions, "Minimal")),
                }
                ti = get_target_info()
                ensure_collection(ti.get("collection","prediction_events"))
                ok = save_prediction_event(
                    ti.get("collection") or "prediction_results",
                    {
                        "kind": "combined_multi",
                        "category_code": code,
                        "combined_label": combined_department_label,
                        "patient_key": key,
                        "patient_identity_enc": enc,
                        "patient_data": patient_data,
                        "feature_names": feature_names,
                        "top": [
                            {
                                "disease_id": p.get("disease_id"),
                                "disease_name": p.get("disease_name"),
                                "probability": p.get("probability"),
                                "risk_level": p.get("risk_level"),
                            }
                            for p in top_all
                        ],
                        "risk_counts": risk_counts,
                        "total_evaluated": len(predictions),
                    },
                )
                # Note: this might overwrite the fused status if both run
                st.session_state["db_write_status"] = {
                    "ok": bool(ok), 
                    "error": get_last_error() if not ok else None, 
                    "db": ti.get("db"), 
                    "collection": ti.get("collection") or "Events"
                }
                if ok:
                    set_event_identity_cipher(ok, key, ident, ti.get("collection"))
                    dek = compute_event_key(ok, key)
                    st.session_state["last_dek"] = dek
                    st.session_state["last_ev_id"] = ok
            except Exception as e:
                st.session_state["db_write_status"] = {"ok": False, "error": str(e)}
        st.rerun()
    state_key = f"last_combined_results_{code}"
    if state_key not in st.session_state:
        st.markdown(f"_Click **Run {choice} prediction** to see results._")
        return
    results = st.session_state[state_key]
    st.subheader(f"{choice} predictions (from fused dataset model)")
    ident = st.session_state.get(f"patient_combined_{code}_identity", {})
    enc = encrypt_identity(ident)
    prev = st.session_state.get(f"prev_info_combined_{code}", {})
    st.markdown("### Patient")
    st.markdown(f"- Name: {enc.get('name_enc','')[:16]}…")
    st.markdown(f"- Address: {('' if not ident.get('address') else '•••')}")
    st.markdown(f"- Phone: {enc.get('phone_enc','')[:16]}…")
    st.markdown(f"- Mail ID: {enc.get('email_enc','')[:16]}…")
    if isinstance(prev, dict) and prev.get("count", 0) > 0:
        st.info(f"Returning patient — {prev.get('count')} previous visit(s).")
    labels_by_code = {
        "cml": {
            "metabolic_syndrome": "Metabolic syndrome (proxy)",
            "multi_morbidity": "Multi-morbidity (2+ of heart/diabetes/liver)",
            "nafld_metabolic": "NAFLD–metabolic overlap",
        },
        "resp_met": {
            "resp_metabolic": "Respiratory–metabolic composite risk",
        },
        "cardio_resp": {
            "cardio_respiratory": "Cardio–respiratory overlap",
        },
        "resp_liver": {
            "resp_liver": "Respiratory–hepatic overlap",
        },
        "resp_diabetes": {
            "resp_diabetes": "Respiratory–diabetes overlap",
        },
        "liver_met": {
            "hepato_metabolic": "Hepato–metabolic overlap",
            "nafld_metabolic": "NAFLD–metabolic overlap",
        },
        "resp_liver_met": {
            "resp_liver_met": "Respiratory–liver–metabolic composite",
            "multi_morbidity_rlm": "Multi-morbidity (≥2 of lung/liver/diabetes)",
        },
        "cardio_met": {
            "cardio_metabolic": "Cardio–metabolic overlap (heart or diabetes)",
        },
        "cardio_liver": {
            "cardio_liver": "Cardio–hepatic overlap (heart or liver)",
        },
        "cardio_resp_liver": {
            "cardio_resp_liver": "Cardio–respiratory–liver overlap (any of 3)",
            "multi_morbidity_3": "Multi-morbidity (≥2 of heart/lung/liver)",
        },
        "crml_all": {
            "multi_system": "Multi-system morbidity (≥2 of heart/lung/liver/diabetes)",
            "any_condition": "Any condition present among the four systems",
        },
    }
    targets = TARGETS_BY_CATEGORY.get(code, [])
    # Suppress specific targets in display for combined categories
    if code == "cml":
        targets = [t for t in targets if t != "nafld_metabolic"]
    for t in targets:
        r = results.get(t, {})
        pred = r.get("prediction", 0)
        prob = r.get("probability", 0)
        st.metric(labels_by_code.get(code, {}).get(t, t), f"{'Yes' if pred == 1 else 'No'} ({prob:.1%})")
    st.markdown("---")
    captions = {
        "cml": "Trained on combined_cardio_metabolic_liver.csv (Heart + Diabetes + Liver aligned on age/sex).",
        "resp_met": "Trained on combined_respiratory_metabolic.csv (Lung + Heart + Diabetes aligned on age/sex).",
        "cardio_resp": "Trained on combined_cardio_respiratory.csv (Heart + Lung aligned on age/sex).",
        "resp_liver": "Trained on combined_respiratory_liver.csv (Lung + Liver aligned on age/sex).",
        "resp_diabetes": "Trained on combined_respiratory_diabetes.csv (Lung + Diabetes aligned on age/sex).",
        "liver_met": "Trained on combined_liver_metabolic.csv (Liver + Diabetes aligned on age/sex).",
        "resp_liver_met": "Trained on combined_respiratory_liver_metabolic.csv (Lung + Liver + Diabetes aligned on age/sex).",
        "cardio_met": "Trained on combined_cardio_metabolic.csv (Heart + Diabetes aligned on age/sex).",
        "cardio_liver": "Trained on combined_cardio_liver.csv (Heart + Liver aligned on age/sex).",
        "cardio_resp_liver": "Trained on combined_cardio_respiratory_liver.csv (Heart + Lung + Liver aligned on age/sex).",
        "crml_all": "Trained on combined_all_systems.csv (Heart + Lung + Liver + Diabetes aligned on age/sex).",
    }
    st.caption(captions.get(code, "Combined category model."))

    st.markdown("---")
    st.subheader(f"{choice} — Multi-Disease Predictions")
    st.markdown("Predictions are computed from evidence-based medical criteria across all relevant specialties with XAI explanations and clinical recommendations.")
    combined_department_label = {
        "cml": "Cardio–Metabolic–Liver",
        "resp_met": "Respiratory–Metabolic",
        "cardio_resp": "Cardio–Respiratory",
        "cardio_met": "Cardio–Metabolic",
        "cardio_liver": "Cardio–Liver",
        "cardio_resp_liver": "Cardio–Respiratory–Liver",
        "crml_all": "Cardio–Respiratory–Metabolic–Liver",
        "resp_liver": "Respiratory–Liver",
        "resp_diabetes": "Respiratory–Diabetes",
        "liver_met": "Liver–Metabolic",
        "resp_liver_met": "Respiratory–Liver–Metabolic",
    }.get(code)
    if combined_department_label:
        pred_key = f"last_combined_multi_{code}"
        if pred_key in st.session_state:
            predictions = st.session_state[pred_key]
            patient_data = st.session_state.get(f"last_combined_multi_patient_{code}", {})
            feature_names = st.session_state.get(f"last_combined_multi_features_{code}", [])
            
            top = get_top_diseases(predictions, top_k=30, min_probability=0.05)
            if not top:
                st.info("No combined conditions above 5% probability. Adjust parameters and run again.")
            else:
                high = get_diseases_by_risk(predictions, "High")
                medium = get_diseases_by_risk(predictions, "Medium")
                low = get_diseases_by_risk(predictions, "Low")
                minimal = get_diseases_by_risk(predictions, "Minimal")
                metric_cols = st.columns(5)
                metric_cols[0].metric("🔴 High Risk", len(high))
                metric_cols[1].metric("🟠 Medium Risk", len(medium))
                metric_cols[2].metric("🟢 Low Risk", len(low))
                metric_cols[3].metric("⚪ Minimal Risk", len(minimal))
                metric_cols[4].metric("📋 Total Evaluated", len(predictions))
                st.markdown("### Top Combined Conditions by Probability")
                comp_df = create_comparison_data(top)
                fig = px.bar(comp_df.head(20), x="Disease", y="Probability", color="Probability",
                             color_continuous_scale=["#64b5f6", "#1e88e5", "#0d47a1"])
                fig.update_layout(xaxis_tickangle=-45, height=400, paper_bgcolor='rgba(0,0,0,0)',
                                  plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("### Combined Condition List")
                per_page = 10
                all_list = [
                    {**v, "disease_id": k}
                    for k, v in predictions.items()
                    if v["probability"] >= 0.05
                ]
                all_list.sort(key=lambda x: x["probability"], reverse=True)
                total = len(all_list)
                page = st.number_input("Page", min_value=1, max_value=max(1, (total + per_page - 1) // per_page),
                                      value=1, key=f"page_multi_{code}")
                start = (page - 1) * per_page
                for p in all_list[start : start + per_page]:
                    risk_emoji = "🔴" if p['risk_level'] == "High" else "🟠" if p['risk_level'] == "Medium" else "🟢" if p['risk_level'] == "Low" else "⚪"
                    with st.expander(f"{risk_emoji} {p['disease_name']} — {p['probability']:.1%}", expanded=False):
                        st.markdown(f"**Risk Level:** {p['risk_level']}")
                        st.markdown(p["explanation"])
                        st.markdown("---")
                        col_info1, col_info2, col_info3 = st.columns(3)
                        col_info1.caption(f"**Criteria Met:**\n{', '.join(p.get('criteria_met', [])[:8])}")
                        col_info2.caption(f"**Suggested Tests:**\n{', '.join(p.get('diagnostic_tests', [])[:5])}")
                        col_info3.caption(f"**Specialists:**\n{', '.join(p.get('specialists', [])[:3])}")
                        st.markdown("### Clinical Recommendations")
                        tests = ', '.join(p.get('diagnostic_tests', [])[:5]) or 'Discuss appropriate diagnostic testing with the clinical team.'
                        specs = ', '.join(p.get('specialists', [])[:3]) or 'Refer to appropriate specialist based on symptoms and risk.'
                        st.markdown(f"- Prioritize: {tests}")
                        st.markdown(f"- Consult: {specs}")
                st.markdown("---")
                st.subheader("🤖 XAI for Combined Conditions")
                disease_options = [k for k, v in predictions.items() if v["probability"] >= 0.05]
                if disease_options:
                    sel = st.selectbox(
                        "Select a condition to analyze:",
                        options=disease_options,
                        format_func=lambda k: f"{predictions[k]['disease_name']} ({predictions[k]['probability']:.1%})",
                        key=f"xai_multi_{code}",
                    )
                    if sel:
                        p = predictions[sel]
                        xai = generate_disease_explanation_xai(
                            p["disease_name"], patient_data, feature_names, combined_department_label,
                            p["probability"], p.get("criteria_met", []),
                        )
                        st.markdown(f"**Medical Rationale for {p['disease_name']}:**")
                        st.markdown(xai["medical_rationale"])
                        imp = xai["feature_importance"]
                        if imp:
                            st.markdown("**Feature Importance:**")
                            imp_df = pd.DataFrame(list(imp.items()), columns=["Feature", "Importance"])
                            imp_df["Importance"] = pd.to_numeric(imp_df["Importance"], errors="coerce")
                            imp_df = imp_df.dropna()
                            imp_df = imp_df.sort_values("Importance", ascending=True)
                            if not imp_df.empty:
                                st.bar_chart(imp_df.set_index("Feature"))
                            else:
                                st.info("No feature importance data available.")
                        else:
                            st.info("Feature importance not available for this condition.")
                st.markdown("---")
                st.subheader("🩺 Clinical Recommendations")
                rec_tests = []
                rec_specs = []
                for p in top[:10]:
                    rec_tests.extend(p.get("diagnostic_tests", [])[:3])
                    rec_specs.extend(p.get("specialists", [])[:2])
                rec_tests = list(dict.fromkeys(rec_tests))
                rec_specs = list(dict.fromkeys(rec_specs))
                st.markdown(f"**Priority Tests:** {', '.join(rec_tests) if rec_tests else 'Review condition-specific tests above.'}")
                st.markdown(f"**Consult Specialists:** {', '.join(rec_specs) if rec_specs else 'Review specialist suggestions above.'}")


def _mask_value(v):
    try:
        if isinstance(v, (int, float)):
            return "•••"
        if isinstance(v, str) and len(v) > 0:
            return v[:2] + "…" if len(v) > 2 else "…"
        if isinstance(v, list):
            return f"[{len(v)}]"
        if isinstance(v, dict):
            return "{…}"
        return "…"
    except Exception:
        return "…"


def render_mongo_page():
    st.markdown("""
    <div class="section-header">
        <h3>🗄️ Mongo DB — Prediction Logs</h3>
    </div>
    """, unsafe_allow_html=True)
    status = {}
    try:
        status = get_db_status()
    except Exception:
        status = {}
    if status.get("connected"):
        st.success(f"Connected to MongoDB ({status.get('db','')})")
        if status.get("host"):
            st.caption(f"Cluster Host: `{status.get('host')}`")
        # Mask the URI to hide the password
        uri = getenv("MONGODB_URI") or ""
        if "@" in uri:
            parts = uri.split("@")
            prefix = parts[0].split("://")[0] + "://"
            user_pass = parts[0].split("://")[1]
            if ":" in user_pass:
                user = user_pass.split(":")[0]
                masked_uri = f"{prefix}{user}:****@{parts[1]}"
            else:
                masked_uri = f"{prefix}****@{parts[1]}"
            st.caption(f"Connection URI: `{masked_uri}`")
            
        # Display the result of the last database write operation
        write_status = st.session_state.get("db_write_status")
        if isinstance(write_status, dict):
            if write_status.get("ok"):
                st.info(f"✅ Last prediction saved to `{write_status.get('db')}.{write_status.get('collection')}`")
                ev_id = st.session_state.get("last_ev_id")
                dek = st.session_state.get("last_dek")
                if ev_id and dek:
                    st.success(f"**Event ID:** `{ev_id}`\n\n**Decryption Key:** `{dek}`")
                    st.info("Use these keys in the **Secure Patient Report** section to unlock the patient's identity.")
            else:
                st.error(f"❌ Failed to save last prediction: {write_status.get('error')}")
            # Clear it so it doesn't stay forever
            del st.session_state["db_write_status"]
    else:
        err = status.get("error", "Unknown error")
        st.warning(f"MongoDB not connected: {err}")
        return
    ti = get_target_info()
    ensure_collection(ti.get("collection","prediction_events"))
    ensure_collection("audit_blocks")
    st.caption(f"Target: {ti.get('db','?')}.{ti.get('collection','prediction_events')}")
    with st.expander("Audit Chain"):
        if st.button("Verify audit chain", key="verify_audit"):
            res = verify_audit_chain()
            if res.get("ok"):
                st.success(f"Audit chain valid ({res.get('count',0)} blocks)")
            else:
                st.error(f"Audit chain invalid ({res.get('reason','')})")
    kinds = st.multiselect("Filter by kind", ["department", "combined_fused", "combined_multi"], default=[])
    limit = st.slider("Rows", 10, 500, 100, 10)
    data = fetch_events(limit=limit, kinds=kinds if kinds else None, collection_name=ti.get("collection"))
    hidden_ids = set(st.session_state.get("web_deleted_ids", []))
    data = [d for d in data if str(d.get("_id","")) not in hidden_ids]
    if not data:
        st.info("No events found.")
        return
    patient_filter = st.text_input("Filter by patient (email or phone)", value="", key="patient_filter")
    if isinstance(patient_filter, str) and len(patient_filter.strip()) > 0:
        q = patient_filter.strip().lower()
        key_guess = compute_patient_key({"email": q if "@" in q else "", "phone": q if "@" not in q else ""})
        data = [d for d in data if (d.get("patient_key") == key_guess)]
    if st.button("Restore hidden rows (web only)", key="restore_hidden"):
        st.session_state["web_deleted_ids"] = []
        st.rerun()
    rows = []
    for d in data:
        rc = d.get("risk_counts") if isinstance(d.get("risk_counts"), dict) else {}
        pi = d.get("patient_identity_enc") or {}
        rows.append({
            "Time": d.get("ts", ""),
            "Kind": d.get("kind", ""),
            "Department": d.get("department", ""),
            "Category": d.get("category_code", ""),
            "Combined": d.get("combined_label", ""),
            "Total": d.get("total_evaluated", ""),
            "High": rc.get("High", 0),
            "Medium": rc.get("Medium", 0),
            "Low": rc.get("Low", 0),
            "Minimal": rc.get("Minimal", 0),
            "PatientName": (pi.get("name_enc","")[:10] + "…") if pi.get("name_enc") else "",
            "Email": (pi.get("email_enc","")[:10] + "…") if pi.get("email_enc") else "",
            "Phone": (pi.get("phone_enc","")[:10] + "…") if pi.get("phone_enc") else "",
            "PatientKey": d.get("patient_key",""),
            "Id": d.get("_id", ""),
            "ViewPatient": f"?nav={SECURE_REPORT_PAGE}&ev={d.get('_id','')}",
        })
    df = pd.DataFrame(rows)
    if "Delete" not in df.columns:
        df["Delete"] = False
    edited = st.data_editor(
        df,
        use_container_width=True,
        hide_index=True,
        key="mongo_editor",
        column_config={
            "Delete": st.column_config.CheckboxColumn("🗑️", help="Tick to hide this row (web only)", default=False),
            "ViewPatient": st.column_config.LinkColumn("View Patient 🔑", help="Open secure patient report", display_text="Open")
        },
    )
    try:
        marked = set([str(x) for x in edited.loc[edited["Delete"], "Id"].tolist()])
    except Exception:
        marked = set()
    prev_marked = set(st.session_state.get("marked_for_delete_ids", []))
    new_marks = marked - prev_marked
    if new_marks:
        hid = set(st.session_state.get("web_deleted_ids", []))
        hid.update(new_marks)
        st.session_state["web_deleted_ids"] = list(hid)
        st.session_state["marked_for_delete_ids"] = list(marked)
        st.rerun()
    else:
        st.session_state["marked_for_delete_ids"] = list(marked)
    with st.expander("Details"):
        idx = st.number_input("Row", min_value=1, max_value=len(data), value=1)
        doc = data[int(idx) - 1]
        masked_patient = {}
        pdict = doc.get("patient_data", {})
        if isinstance(pdict, dict):
            for k, v in pdict.items():
                masked_patient[k] = _mask_value(v)
        pi = doc.get("patient_identity_enc") or {}
        preview = {
            "id": doc.get("_id", ""),
            "time": doc.get("ts", ""),
            "kind": doc.get("kind", ""),
            "department": doc.get("department", ""),
            "category_code": doc.get("category_code", ""),
            "combined_label": doc.get("combined_label", ""),
            "total_evaluated": doc.get("total_evaluated", ""),
            "risk_counts": doc.get("risk_counts", {}),
            "top_count": len(doc.get("top", [])) if isinstance(doc.get("top"), list) else 0,
            "patient_data_preview": masked_patient,
            "patient_identity_enc": {"name": pi.get("name_enc",""), "email": pi.get("email_enc",""), "phone": pi.get("phone_enc","")},
            "patient_key": doc.get("patient_key",""),
        }
        st.json(preview)
        del_id = str(doc.get("_id",""))
        if st.button("Delete this row (web only)", key=f"del_{del_id}"):
            hid = set(st.session_state.get("web_deleted_ids", []))
            hid.add(del_id)
            st.session_state["web_deleted_ids"] = list(hid)
            st.rerun()
    st.markdown("---")
    st.caption("Stored in MongoDB; sensitive fields are masked in this view.")
    proj = None
    cluster = None
    try:
        proj = st.secrets.get("MONGODB_ATLAS_PROJECT")
    except Exception:
        proj = None
    if not proj:
        proj = getenv("MONGODB_ATLAS_PROJECT")
    try:
        cluster = st.secrets.get("MONGODB_CLUSTER_ID")
    except Exception:
        cluster = None
    if not cluster:
        cluster = getenv("MONGODB_CLUSTER_ID")
    if proj and cluster:
        dbn = ti.get("db","diagnostics")
        cn = ti.get("collection","prediction_events")
        url = f"https://cloud.mongodb.com/v2/{proj}#/explorer/{cluster}/{dbn}/{cn}/find"
        st.markdown(f"[Open in MongoDB Data Explorer]({url})")
    else:
        st.markdown("[Open MongoDB Atlas](https://cloud.mongodb.com/)")

def render_secure_report_page():
    st.markdown("""
    <div class="section-header">
        <h3>🔒 Secure Patient Report</h3>
    </div>
    """, unsafe_allow_html=True)
    ev = st.session_state.get("secure_ev") or ""
    try:
        q = dict(st.query_params)
        qev = q.get("ev")
        if isinstance(qev, list):
            qev = qev[0] if qev else None
        if qev:
            ev = qev
    except Exception:
        pass
    ev = st.text_input("Event ID", value=ev, key="secure_ev_input")
    dek = st.text_input("Decryption Key", value="", type="password", key="secure_ev_key")
    if st.button("Unlock", type="primary", key="btn_unlock"):
        if not ev or not dek:
            st.error("Provide Event ID and Decryption Key.")
            return
        doc = get_event_by_id(ev)
        if not doc:
            st.error("Event not found.")
            return
        pk = doc.get("patient_key") or ""
        expected = compute_event_key(ev, pk) if pk else None
        if not expected or expected != dek:
            st.error("Invalid decryption key.")
            return
        cipher = doc.get("patient_identity_cipher") or ""
        ident = decrypt_blob(cipher, dek) or {}
        st.success("Unlocked")
        st.markdown("### Patient Details")
        st.markdown(f"- Name: {ident.get('name','')}")
        st.markdown(f"- Address: {ident.get('address','')}")
        st.markdown(f"- Phone: {ident.get('phone','')}")
        st.markdown(f"- Mail ID: {ident.get('email','')}")
        st.markdown("### Prediction Summary")
        st.json({
            "time": doc.get("ts",""),
            "kind": doc.get("kind",""),
            "department": doc.get("department",""),
            "category_code": doc.get("category_code",""),
            "combined_label": doc.get("combined_label",""),
            "total_evaluated": doc.get("total_evaluated",""),
            "risk_counts": doc.get("risk_counts", {}),
            "top": doc.get("top", []),
        })
        try:
            pdf_bytes = _build_pdf_report(doc, ident)
            st.session_state[f"pdf_{ev}"] = pdf_bytes
        except Exception as e:
            st.error("PDF generation failed. Ensure reportlab is installed.")
        pdf_data = st.session_state.get(f"pdf_{ev}")
        if isinstance(pdf_data, (bytes, bytearray)):
            st.download_button("Download Report PDF", data=pdf_data, file_name=f"patient_report_{ev}.pdf", mime="application/pdf", key=f"dl_{ev}")

def _build_pdf_report(doc: dict, ident: dict) -> bytes:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from io import BytesIO
        buf = BytesIO()
        c = canvas.Canvas(buf, pagesize=A4)
        w, h = A4
        y = h - 40
        def line(txt: str, dy: int = 18):
            nonlocal y
            c.drawString(40, y, txt)
            y -= dy
        c.setFont("Helvetica-Bold", 14)
        line("Secure Patient Report")
        c.setFont("Helvetica", 10)
        line(f"Event ID: {doc.get('_id','')}")
        line(f"Time: {doc.get('ts','')}")
        line("")
        c.setFont("Helvetica-Bold", 12)
        line("Patient")
        c.setFont("Helvetica", 10)
        line(f"Name: {ident.get('name','')}")
        line(f"Address: {ident.get('address','')}")
        line(f"Phone: {ident.get('phone','')}")
        line(f"Mail ID: {ident.get('email','')}")
        line("")
        c.setFont("Helvetica-Bold", 12)
        line("Summary")
        c.setFont("Helvetica", 10)
        kind = doc.get("kind","")
        dept = doc.get("department","")
        comb = doc.get("combined_label","")
        line(f"Kind: {kind}")
        if dept:
            line(f"Department: {dept}")
        if comb:
            line(f"Combined: {comb}")
        rc = doc.get("risk_counts", {})
        line(f"Risk: High={rc.get('High',0)} Medium={rc.get('Medium',0)} Low={rc.get('Low',0)} Minimal={rc.get('Minimal',0)}")
        line("")
        c.setFont("Helvetica-Bold", 12)
        line("Top Predictions")
        c.setFont("Helvetica", 10)
        top = doc.get("top", [])
        for p in top[:20]:
            nm = p.get("disease_name","")
            pb = p.get("probability", 0)
            rl = p.get("risk_level","")
            line(f"- {nm} ({pb:.1%}) [{rl}]")
        c.showPage()
        c.save()
        pdf = buf.getvalue()
        buf.close()
        return pdf
    except Exception:
        content = f"""Secure Patient Report
Event: {doc.get('_id','')}
Time: {doc.get('ts','')}

Patient
Name: {ident.get('name','')}
Address: {ident.get('address','')}
Phone: {ident.get('phone','')}
Mail ID: {ident.get('email','')}
"""
        txt = content.encode("latin-1", errors="ignore")
        pdf = (
            b"%PDF-1.4\n"
            b"1 0 obj<<>>endobj\n"
            b"2 0 obj<< /Length 3 0 R >>stream\n" + txt + b"\nendstream\nendobj\n"
            b"3 0 obj 10 endobj\n"
            b"4 0 obj<< /Type /Page /Parent 5 0 R /MediaBox [0 0 612 792] /Contents 2 0 R >>endobj\n"
            b"5 0 obj<< /Type /Pages /Kids [4 0 R] /Count 1 >>endobj\n"
            b"6 0 obj<< /Type /Catalog /Pages 5 0 R >>endobj\n"
            b"xref\n0 7\n0000000000 65535 f \n"
            b"trailer<< /Root 6 0 R /Size 7 >>\nstartxref\n0\n%%EOF"
        )
        return pdf

def render_all_diseases_page():
    pass

def main():
    qp = {}
    try:
        qp = dict(st.query_params)
    except Exception:
        qp = {}
    nav_q = qp.get("nav")
    if isinstance(nav_q, list):
        nav_q = nav_q[0] if nav_q else None
    if nav_q and (nav_q in DEPARTMENTS or nav_q in (CROSS_DISEASE_PAGE, MONGO_PAGE, SECURE_REPORT_PAGE)):
        st.session_state["nav_page"] = nav_q
    # Sidebar navigation (professional hospital nav)
    nav_options = ["Dashboard (Home)", CROSS_DISEASE_PAGE] + DEPARTMENTS + [MONGO_PAGE, SECURE_REPORT_PAGE]
    current_page = st.session_state.get("nav_page", "Dashboard")
    with st.sidebar:
        st.markdown("### 🏥 Navigation")
        idx = nav_options.index(current_page) if current_page in nav_options else 0
        nav = st.radio(
            "Go to",
            nav_options,
            index=idx,
            key="nav_radio",
            label_visibility="collapsed",
        )
        page = "Dashboard" if nav == "Dashboard (Home)" else (CROSS_DISEASE_PAGE if nav == CROSS_DISEASE_PAGE else nav)
        st.session_state["nav_page"] = page
        st.markdown("---")
        if page not in ("Dashboard", CROSS_DISEASE_PAGE):
            st.markdown(f"### {page}")
            st.markdown(f"**{get_department_disease_count(page)}** conditions evaluated")
            st.markdown("---")
            st.markdown("**Quick Links:**")
            st.markdown("- Adjust parameters in the form above")
            st.markdown("- Click 'Run Prediction' to evaluate")
            st.markdown("- View results below")
        
        st.markdown("---")
        st.markdown("""
        <small>**About This System**</small>
        
        This diagnostic system supports clinicians by providing evidence-based disease predictions based on patient parameters.
        
        <small>**Disclaimer:** For clinical support only. Not a substitute for professional medical diagnosis.</small>
        """, unsafe_allow_html=True)
    
    status = {}
    try:
        status = get_db_status()
    except Exception:
        status = {}
    if status.get("connected"):
        st.success(f"Connected to MongoDB ({status.get('db','')})")
        if status.get("host"):
            st.caption(f"Cluster Host: `{status.get('host')}`")
        # Mask the URI to hide the password
        uri = getenv("MONGODB_URI") or ""
        if "@" in uri:
            parts = uri.split("@")
            prefix = parts[0].split("://")[0] + "://"
            user_pass = parts[0].split("://")[1]
            if ":" in user_pass:
                user = user_pass.split(":")[0]
                masked_uri = f"{prefix}{user}:****@{parts[1]}"
            else:
                masked_uri = f"{prefix}****@{parts[1]}"
            st.caption(f"Connection URI: `{masked_uri}`")
    else:
        err = status.get("error") or "Unknown connection failure"
        st.warning(f"MongoDB not connected: {err}")
        with st.expander("Set MongoDB connection details"):
            mode = st.radio("Configure with", ["Full URI", "Host, Username, Password"], index=0, key="db_cfg_mode")
            db_name_input = st.text_input("Database name", value="diagnostics", key="db_name_inline")
            err = status.get("error")
            if err:
                st.caption(f"Last error: {err}")
            if mode == "Full URI":
                uri_input = st.text_input("MongoDB URI", type="password", value="", key="db_uri_inline")
                if st.button("Save and reconnect", key="btn_save_db"):
                    if uri_input:
                        environ["MONGODB_URI"] = uri_input.strip()
                    if db_name_input:
                        environ["MONGODB_DB"] = db_name_input.strip()
                    st.rerun()
            else:
                host = st.text_input("SRV Host", value="cluster0.xcctl.mongodb.net", key="db_host")
                user = st.text_input("Username", value="Dbproject", key="db_user")
                pwd = st.text_input("Password", type="password", value="", key="db_pwd")
                if st.button("Save and reconnect", key="btn_save_db_parts"):
                    if host and user and pwd:
                        environ["MONGODB_SRV_HOST"] = host.strip()
                        environ["MONGODB_USERNAME"] = user.strip()
                        environ["MONGODB_PASSWORD"] = pwd.strip()
                    if db_name_input:
                        environ["MONGODB_DB"] = db_name_input.strip()
                    st.rerun()
    if page != "Dashboard":
        render_header()
    if page == "Dashboard":
        render_dashboard()
    elif page == CROSS_DISEASE_PAGE:
        render_cross_disease_page()
    elif page == MONGO_PAGE:
        render_mongo_page()
    elif page == SECURE_REPORT_PAGE:
        render_secure_report_page()
    else:
        render_diagnostic_page(page)


if __name__ == "__main__":
    main()
