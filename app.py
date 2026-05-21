import streamlit as st
from util import *
from groq import Groq
import logging
import tempfile
import os
from rag_pipeline import RAGPipeline
import time
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

# Configure logging for better debugging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(page_icon="🦉", layout="wide", page_title="Scholr")


# ─────────────────────────────────────────────
# GLOBAL CSS — Modern Dark SaaS with Glassmorphism
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ══════════════════════════════════════
   FONTS — Distinctive pairing
   ══════════════════════════════════════ */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ══════════════════════════════════════
   CSS VARIABLES — Design tokens
   ══════════════════════════════════════ */
:root {
    --bg-base:        #0a0b0f;
    --bg-surface:     #12141a;
    --bg-elevated:    #1a1d27;
    --bg-glass:       rgba(255,255,255,0.04);
    --bg-glass-hover: rgba(255,255,255,0.07);

    --accent:         #ff4b6e;
    --accent-glow:    rgba(255,75,110,0.25);
    --accent-soft:    rgba(255,75,110,0.12);
    --accent-orange:  #ff8c42;
    --accent-amber:   #ffc107;

    --text-primary:   #f0f2f8;
    --text-secondary: #8b90a7;
    --text-muted:     #4a4f66;

    --border:         rgba(255,255,255,0.08);
    --border-accent:  rgba(255,75,110,0.4);

    --radius-sm:  6px;
    --radius-md:  12px;
    --radius-lg:  18px;
    --radius-xl:  24px;

    --shadow-glow: 0 0 40px rgba(255,75,110,0.15);
    --shadow-card: 0 8px 32px rgba(0,0,0,0.4);
    --transition:  all 0.22s cubic-bezier(0.4, 0, 0.2, 1);
}

/* ══════════════════════════════════════
   BASE RESET
   ══════════════════════════════════════ */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background-color: var(--bg-base) !important;
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text-primary) !important;
}

/* Subtle animated grid background */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(255,75,110,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,75,110,0.03) 1px, transparent 1px);
    background-size: 48px 48px;
    pointer-events: none;
    z-index: 0;
}
            
/* ══════════════════════════════════════
   REMOVE HEADER ANCHOR LINKS
   ══════════════════════════════════════ */
/* This hides the clickable '#' symbol next to all headers */
button.step-up, .stMarkdown [data-testid="stHeaderActionElements"] {
    display: none !important;
}

/* Only hide anchor icons, not containers */
.stMarkdown [data-testid="stHeaderActionElements"] {
    display: none !important;
}

/* Ensures headers don't show the link icon on hover */
h1 a, h2 a, h3 a, h4 a, h5 a, h6 a {
    display: none !important;
}

/* ══════════════════════════════════════
   MAIN CONTAINER
   ══════════════════════════════════════ */
/* Keep header minimal WITHOUT breaking expanders */
header {
    background: transparent !important;
}

/* DO NOT hide header children completely */
/* Just reduce visual noise instead */
header [data-testid="stToolbar"] {
    display: none !important;
}

/* Optional: tighten spacing */
[data-testid="stAppViewContainer"] {
    padding-top: 0 !important;
}

[data-testid="block-container"] {
    padding-top: 0rem !important;    /* Removes the gap at the very top */
    padding-left: 3rem !important;
    padding-right: 3rem !important;
    padding-bottom: 2rem !important;
    max-width: 1200px !important;
}

.brand-header {
    margin-top: -1rem;               /* Pulls the logo up further if needed */
    padding: 0.5rem 0 1rem 0;
}

/* ══════════════════════════════════════
   HEADER / BRAND
   ══════════════════════════════════════ */
.brand-header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 0.5rem 0 1.5rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2.5rem;
}

.brand-logo {
    width: 44px;
    height: 44px;
    background: transparent;
    border-radius: var(--radius-md);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    box-shadow: 0 4px 20px rgba(59,130,246,0.25);
    flex-shrink: 0;
}

.brand-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.7rem;
    font-weight: 800;
    background: linear-gradient(90deg, var(--text-primary) 40%, var(--accent));
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
    line-height: 1;
}

.brand-tagline {
    font-size: 0.78rem;
    color: var(--text-muted);
    font-weight: 400;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-top: 3px;
}

/* ══════════════════════════════════════
   UPLOAD SECTION — Hero Layout
   ══════════════════════════════════════ */
.upload-hero {
    text-align: center;
    padding: 3rem 0 2.5rem 0;
}

.upload-hero h2 {
    font-family: 'Syne', sans-serif !important;
    font-size: 2.4rem !important;
    font-weight: 800 !important;
    color: var(--text-primary) !important;
    letter-spacing: -1px !important;
    margin-bottom: 0.75rem !important;
    line-height: 1.1 !important;
}

.upload-hero p {
    font-size: 1.05rem !important;
    color: var(--text-secondary) !important;
    max-width: 560px !important;
    margin: 0 auto 2.5rem auto !important;
    line-height: 1.7 !important;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--accent-soft);
    border: 1px solid var(--border-accent);
    color: var(--accent);
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    padding: 5px 14px;
    border-radius: 100px;
    margin-bottom: 1.5rem;
}

/* ══════════════════════════════════════
   FILE UPLOADER — Redesigned Drop Zone
   ══════════════════════════════════════ */
div[data-testid="stFileUploader"] {
    background: var(--bg-glass) !important;
    border: 2px dashed var(--border-accent) !important;
    border-radius: var(--radius-xl) !important;
    padding: 2.5rem 2rem !important;
    transition: var(--transition) !important;
    backdrop-filter: blur(12px) !important;
    position: relative;
    overflow: hidden;
}

div[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
    background: rgba(255,75,110,0.06) !important;
    box-shadow: var(--shadow-glow) !important;
}

div[data-testid="stFileUploader"] div[data-testid="stFileUploaderDropzone"] {
    min-height: 140px !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 16px !important;
}

div[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(135deg, var(--accent), var(--accent-orange)) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--radius-md) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.5rem !important;
    transition: var(--transition) !important;
    box-shadow: 0 4px 16px var(--accent-glow) !important;
}

div[data-testid="stFileUploaderDropzone"] button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px var(--accent-glow) !important;
}

div[data-testid="stFileUploaderDropzone"] p {
    color: var(--text-muted) !important;
    font-size: 0.85rem !important;
}

div[data-testid="stFileUploaderDropzoneInstructions"] {
    color: var(--text-secondary) !important;
}

/* ══════════════════════════════════════
   FILE STATUS CARDS
   ══════════════════════════════════════ */
.file-card {
    display: flex;
    align-items: center;
    gap: 12px;
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 12px 16px;
    margin: 8px 0;
    transition: var(--transition);
    animation: slideInUp 0.3s ease forwards;
}

.file-card:hover {
    border-color: var(--border-accent);
    background: var(--bg-glass-hover);
}

.file-icon {
    width: 38px;
    height: 38px;
    border-radius: var(--radius-sm);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    flex-shrink: 0;
}

.file-icon.pdf  { background: rgba(239,68,68,0.15); }
.file-icon.docx { background: rgba(59,130,246,0.15); }
.file-icon.pptx { background: rgba(245,158,11,0.15); }

.file-info { flex: 1; min-width: 0; }
.file-name {
    font-weight: 500;
    font-size: 0.9rem;
    color: var(--text-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.file-meta {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 2px;
}

.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    padding: 3px 10px;
    border-radius: 100px;
    white-space: nowrap;
}
.status-success {
    background: rgba(34,197,94,0.12);
    color: #4ade80;
    border: 1px solid rgba(34,197,94,0.25);
}
.status-processing {
    background: rgba(251,191,36,0.12);
    color: #fbbf24;
    border: 1px solid rgba(251,191,36,0.25);
}
.status-error {
    background: rgba(239,68,68,0.12);
    color: #f87171;
    border: 1px solid rgba(239,68,68,0.25);
}
.status-cached {
    background: rgba(139,92,246,0.12);
    color: #a78bfa;
    border: 1px solid rgba(139,92,246,0.25);
}

/* ══════════════════════════════════════
   TOGGLE / RAG OPTION CARD
   ══════════════════════════════════════ */
.rag-toggle-card {
    background: var(--bg-glass);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 14px 18px;
    margin: 1rem 0;
    display: flex;
    align-items: center;
    gap: 12px;
    transition: var(--transition);
}

.rag-toggle-card:hover {
    border-color: var(--border-accent);
    background: var(--bg-glass-hover);
}

/* ══════════════════════════════════════
   BUTTONS
   ══════════════════════════════════════ */
/* Primary CTA */
[data-testid="stButton"] button[kind="primary"],
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent-orange) 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius-md) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.3px !important;
    padding: 0.65rem 1.5rem !important;
    transition: var(--transition) !important;
    box-shadow: 0 4px 20px var(--accent-glow) !important;
    cursor: pointer !important;
    width: 100% !important;
}

div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px var(--accent-glow) !important;
    filter: brightness(1.08) !important;
}

div[data-testid="stButton"] > button:active {
    transform: translateY(0px) !important;
}

/* Secondary buttons (Anything that isn't the main Pink/Orange CTA) */
div[data-testid="stButton"] button {
    color: #ffffff !important; /* Forces text to white for readability */
}

/* Specific styling for the non-primary buttons to make them look distinct but readable */
div[data-testid="stButton"] button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    color: #ffffff !important;
    box-shadow: none !important;
}

div[data-testid="stButton"] button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.1) !important;
    border-color: var(--accent) !important;
    box-shadow: none !important;
}

div[data-testid="stButton"]:has(button[data-testid*="view_content"]) > button:hover,
div[data-testid="stButton"]:has(button[data-testid*="upload_new"]) > button:hover {
    border-color: var(--border-accent) !important;
    color: var(--text-primary) !important;
    background: var(--bg-glass-hover) !important;
}

/* ══════════════════════════════════════
   CHAT — Message Bubbles
   ══════════════════════════════════════ */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.25rem 0 !important;
    margin: 0.5rem 0 !important;
}

/* User message bubble */
[data-testid="stChatMessage"][data-testid*="user"],
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    flex-direction: row-reverse !important;
}

/* Chat avatar sizing */
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"] {
    width: 36px !important;
    height: 36px !important;
    border-radius: 50% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 18px !important;
    flex-shrink: 0 !important;
}

[data-testid="chatAvatarIcon-user"] {
    background: linear-gradient(135deg, var(--accent), var(--accent-orange)) !important;
    box-shadow: 0 2px 12px var(--accent-glow) !important;
}

[data-testid="chatAvatarIcon-assistant"] {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
}

/* Message content area */
[data-testid="stChatMessage"] .stMarkdown {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-lg) !important;
    padding: 14px 18px !important;
    font-size: 0.95rem !important;
    line-height: 1.7 !important;
    color: var(--text-primary) !important;
    max-width: 85% !important;
    transition: var(--transition) !important;
}

[data-testid="stChatMessage"] .stMarkdown:hover {
    border-color: rgba(255,255,255,0.12) !important;
}

/* User message — accent pill */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) .stMarkdown {
    background: var(--accent-soft) !important;
    border-color: var(--border-accent) !important;
    border-radius: var(--radius-lg) var(--radius-sm) var(--radius-lg) var(--radius-lg) !important;
    margin-left: auto !important;
}

/* Assistant message bubble */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stMarkdown {
    border-radius: var(--radius-sm) var(--radius-lg) var(--radius-lg) var(--radius-lg) !important;
}

/* ══════════════════════════════════════
   CHAT INPUT
   ══════════════════════════════════════ */
[data-testid="stChatInput"] {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-xl) !important;
    padding: 4px 8px !important;
    transition: var(--transition) !important;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3) !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-glow), 0 4px 24px rgba(0,0,0,0.3) !important;
}

[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    caret-color: var(--accent) !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: var(--text-muted) !important;
}

[data-testid="stChatInputSubmitButton"] button {
    background: linear-gradient(135deg, var(--accent), var(--accent-orange)) !important;
    border-radius: 50% !important;
    width: 36px !important;
    height: 36px !important;
    border: none !important;
    box-shadow: 0 2px 10px var(--accent-glow) !important;
}

/* ══════════════════════════════════════
   THINKING / DEBUG PANEL
   ══════════════════════════════════════ */
.thinking-container {
    max-height: 280px;
    overflow-y: auto;
    border-radius: var(--radius-md);
    padding: 1rem 1.25rem;
    background: #0d0f15;
    border: 1px solid rgba(255,75,110,0.15);
    font-family: 'DM Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.78rem;
    line-height: 1.6;
    color: #7a8099;
    scrollbar-width: thin;
    scrollbar-color: var(--text-muted) transparent;
}

.thinking-container::-webkit-scrollbar { width: 4px; }
.thinking-container::-webkit-scrollbar-track { background: transparent; }
.thinking-container::-webkit-scrollbar-thumb { background: var(--text-muted); border-radius: 4px; }

/* Thinking indicator — typing pulse */
.thinking-indicator {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.82rem;
    color: var(--text-secondary);
    font-weight: 500;
    padding: 6px 14px;
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: 100px;
    margin-bottom: 10px;
}

.thinking-pulse {
    display: flex;
    gap: 4px;
    align-items: center;
}

.thinking-pulse span {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: var(--accent);
    animation: pulse-dot 1.4s ease-in-out infinite;
}

.thinking-pulse span:nth-child(2) { animation-delay: 0.2s; background: var(--accent-orange); }
.thinking-pulse span:nth-child(3) { animation-delay: 0.4s; background: var(--accent-amber); }

@keyframes pulse-dot {
    0%, 80%, 100% { transform: scale(0.7); opacity: 0.4; }
    40%           { transform: scale(1);   opacity: 1; }
}

/* ══════════════════════════════════════
   EXPANDERS — collapsible debug panels
   ══════════════════════════════════════ */
[data-testid="stExpander"] {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    margin: 6px 0 !important;
    overflow: hidden !important;
    transition: var(--transition) !important;
}

[data-testid="stExpander"]:hover {
    border-color: rgba(255,255,255,0.12) !important;
}

[data-testid="stExpander"] summary {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
    letter-spacing: 0.3px !important;
    padding: 10px 14px !important;
    text-transform: uppercase !important;
}

[data-testid="stExpander"] summary:hover {
    color: var(--text-primary) !important;
}

.streamlit-expanderHeader {
    background-color: transparent !important;
}

/* ══════════════════════════════════════
   SOURCE CITATIONS
   ══════════════════════════════════════ */
.source-citation {
    margin-bottom: 10px;
    border-radius: var(--radius-sm);
    padding: 12px 16px;
    background: rgba(255,75,110,0.04);
    border-left: 3px solid var(--accent);
    font-size: 0.85em;
    max-height: 200px;
    overflow-y: auto;
    color: var(--text-secondary);
    line-height: 1.65;
}

.source-filename {
    font-weight: 600;
    color: var(--accent);
    display: block;
    margin-bottom: 6px;
    padding-bottom: 6px;
    border-bottom: 1px solid rgba(255,75,110,0.2);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* ══════════════════════════════════════
   SIDEBAR — Polished settings panel
   ══════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: var(--bg-surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: var(--text-secondary) !important;
}

.sidebar-section-title {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: var(--text-muted);
    padding: 4px 0 8px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 10px;
}

.sidebar-rag-status {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.8rem;
    color: var(--text-secondary);
    padding: 8px 12px;
    background: var(--bg-glass);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    margin: 6px 0;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
}
.status-dot.green { background: #4ade80; box-shadow: 0 0 6px #4ade80; }
.status-dot.yellow { background: #fbbf24; box-shadow: 0 0 6px #fbbf24; }
.status-dot.gray { background: var(--text-muted); }

/* ══════════════════════════════════════
   CHECKBOX STYLE
   ══════════════════════════════════════ */
[data-testid="stCheckbox"] label {
    color: var(--text-secondary) !important;
    font-size: 0.88rem !important;
}

[data-testid="stCheckbox"] span[data-testid="stCheckboxWidget"] div {
    border-color: var(--border-accent) !important;
}

/* ══════════════════════════════════════
   SUCCESS / INFO / WARNING OVERRIDES
   ══════════════════════════════════════ */
[data-testid="stAlert"] {
    border-radius: var(--radius-md) !important;
    font-size: 0.88rem !important;
    border: none !important;
}

div[data-testid="stAlertSuccess"],
[data-baseweb="notification"][kind="positive"] {
    background: rgba(34,197,94,0.1) !important;
    color: #4ade80 !important;
    border-left: 3px solid #4ade80 !important;
}

div[data-testid="stAlertInfo"],
[data-baseweb="notification"][kind="info"] {
    background: rgba(59,130,246,0.1) !important;
    color: #60a5fa !important;
    border-left: 3px solid #60a5fa !important;
}

div[data-testid="stAlertWarning"],
[data-baseweb="notification"][kind="warning"] {
    background: rgba(251,191,36,0.1) !important;
    color: #fbbf24 !important;
    border-left: 3px solid #fbbf24 !important;
}

div[data-testid="stAlertError"],
[data-baseweb="notification"][kind="negative"] {
    background: rgba(239,68,68,0.1) !important;
    color: #f87171 !important;
    border-left: 3px solid #f87171 !important;
}

/* ══════════════════════════════════════
   SPINNER OVERRIDE
   ══════════════════════════════════════ */
[data-testid="stSpinner"] > div {
    border-top-color: var(--accent) !important;
}

/* ══════════════════════════════════════
   EMPTY STATE
   ══════════════════════════════════════ */
.empty-state {
    text-align: center;
    padding: 5rem 2rem;
    color: var(--text-muted);
}

.empty-state-icon {
    font-size: 3.5rem;
    margin-bottom: 1rem;
    opacity: 0.5;
    filter: grayscale(0.5);
}

.empty-state h3 {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    color: var(--text-secondary);
    margin-bottom: 0.5rem;
    font-weight: 700;
}

.empty-state p {
    font-size: 0.9rem;
    line-height: 1.6;
    max-width: 380px;
    margin: 0 auto;
}

/* ══════════════════════════════════════
   SKELETON LOADER
   ══════════════════════════════════════ */
.skeleton {
    background: linear-gradient(
        90deg,
        var(--bg-elevated) 25%,
        rgba(255,255,255,0.05) 50%,
        var(--bg-elevated) 75%
    );
    background-size: 200% auto;
    animation: skeleton-shimmer 1.5s infinite linear;
    border-radius: var(--radius-sm);
    height: 14px;
    margin: 8px 0;
}

@keyframes skeleton-shimmer {
    0%   { background-position: 200% center; }
    100% { background-position: -200% center; }
}

/* ══════════════════════════════════════
   CHAT SECTION HEADER
   ══════════════════════════════════════ */
.chat-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 0 1rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}

.chat-header h2 {
    font-family: 'Syne', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.3px;
    margin: 0;
}

.chat-badge-rag {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 100px;
    letter-spacing: 0.5px;
}

.chat-badge-rag.active {
    background: rgba(34,197,94,0.1);
    color: #4ade80;
    border: 1px solid rgba(34,197,94,0.25);
}

.chat-badge-rag.inactive {
    background: rgba(139,92,246,0.1);
    color: #a78bfa;
    border: 1px solid rgba(139,92,246,0.25);
}

/* ══════════════════════════════════════
   DIVIDER
   ══════════════════════════════════════ */
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border), transparent);
    margin: 2rem 0;
}

/* ══════════════════════════════════════
   SCROLL BAR GLOBAL
   ══════════════════════════════════════ */
* { scrollbar-width: thin; scrollbar-color: var(--text-muted) transparent; }
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--text-muted); border-radius: 4px; }

/* ══════════════════════════════════════
   ANIMATIONS
   ══════════════════════════════════════ */
@keyframes slideInUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}

@keyframes shimmer {
    0%   { background-position: -100% 0; }
    100% { background-position:  100% 0; }
}

/* ══════════════════════════════════════
   DOWNLOAD BUTTON
   ══════════════════════════════════════ */
[data-testid="stDownloadButton"] button {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-secondary) !important;
    border-radius: var(--radius-md) !important;
    font-size: 0.85rem !important;
    transition: var(--transition) !important;
}

[data-testid="stDownloadButton"] button:hover {
    border-color: var(--border-accent) !important;
    color: var(--text-primary) !important;
    background: var(--bg-glass-hover) !important;
}

/* ══════════════════════════════════════
   TABS
   ══════════════════════════════════════ */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: var(--bg-elevated) !important;
    border-radius: var(--radius-md) !important;
    padding: 4px !important;
    gap: 2px !important;
    border: 1px solid var(--border) !important;
}

[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-muted) !important;
    border-radius: var(--radius-sm) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    transition: var(--transition) !important;
}

[data-testid="stTabs"] [aria-selected="true"] {
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
}

/* ══════════════════════════════════════
   TEXT AREA
   ══════════════════════════════════════ */
textarea {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.88rem !important;
    resize: vertical !important;
}

textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px var(--accent-glow) !important;
}

/* ══════════════════════════════════════
   SELECTBOX / DROPDOWN
   ══════════════════════════════════════ */
[data-testid="stSelectbox"] > div {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
}

/* ══════════════════════════════════════
   FOOTER HIDE
   ══════════════════════════════════════ */
footer { display: none !important; }
#MainMenu { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CACHED BACKEND (unchanged logic)
# ─────────────────────────────────────────────
@st.cache_resource
def get_client():
    api_key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    return Groq(api_key=api_key)


@st.cache_resource
def get_rag_pipeline():
    """Initialize and return a RAG pipeline instance."""
    groq_api_key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    qdrant_url = st.secrets.get("QDRANT_URL") or os.getenv("QDRANT_URL")
    qdrant_api_key = st.secrets.get("QDRANT_API_KEY") or os.getenv("QDRANT_API_KEY")

    pipeline = RAGPipeline(
        groq_api_key=groq_api_key,
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        storage_dir="./storage"
    )
    return pipeline


# ─────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────
def initialize_session_state():
    """Initialize all required session state variables."""
    defaults = {
        "messages": [],
        "expander_states": {},
        "uploaded_files_info": [],
        "knowledge_base_text": "",
        "setup_complete": False,
        "temp_dir": tempfile.mkdtemp(),
        "rag_initialized": False,
        "use_rag": True,
        "pending_prompt": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ─────────────────────────────────────────────
# HELPER — file icon by type
# ─────────────────────────────────────────────
def _file_icon(filename: str) -> tuple[str, str]:
    ext = filename.lower().rsplit(".", 1)[-1]
    mapping = {
        "pdf":  ("📄", "pdf"),
        "docx": ("📝", "docx"),
        "doc":  ("📝", "docx"),
        "pptx": ("📊", "pptx"),
        "ppt":  ("📊", "pptx"),
        "md":   ("📝", "docx"),
        "txt":  ("📄", "pdf"),
    }
    return mapping.get(ext, ("📎", "pdf"))


def _fmt_size(bytes_val: int) -> str:
    if bytes_val < 1024:
        return f"{bytes_val} B"
    elif bytes_val < 1024 ** 2:
        return f"{bytes_val / 1024:.1f} KB"
    else:
        return f"{bytes_val / 1024**2:.1f} MB"


def _file_card_html(name: str, size: int, status: str = "success", status_label: str = "Ready") -> str:
    icon, css_class = _file_icon(name)
    return f"""
    <div class="file-card">
        <div class="file-icon {css_class}">{icon}</div>
        <div class="file-info">
            <div class="file-name">{name}</div>
            <div class="file-meta">{_fmt_size(size)}</div>
        </div>
        <span class="status-badge status-{status}">{status_label}</span>
    </div>
    """


# ─────────────────────────────────────────────
# BRAND HEADER (rendered on every page)
# ─────────────────────────────────────────────
def render_brand_header():
    st.markdown("""
    <div class="brand-header">
        <div class="brand-logo">🦉</div>
        <div>
            <div class="brand-title">Scholr</div>
            <div class="brand-tagline">Upload. Ask. Understand.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# UPLOAD INTERFACE
# ─────────────────────────────────────────────
def upload_interface():
    """Upload screen — modern hero layout."""

    # ── Hero copy
    st.markdown("""
<div class="upload-hero">
    <div class="hero-badge">✦ AI-Powered RAG</div>
    <h2 id="upload-title">Chat With Your Documents</h2>
    <p>
        Drop in your PDFs, PowerPoints, or Word docs.
        Scholr will index them and give you instant,
        cited answers from your own content.
    </p>
</div>
""", unsafe_allow_html=True)

    # ── RAG toggle — centred card
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="rag-toggle-card">
            <span style="font-size:1.3rem;">⚡</span>
            <div style="flex:1">
                <div style="font-size:0.88rem;font-weight:600;color:var(--text-primary)">
                    Advanced RAG Retrieval
                </div>
                <div style="font-size:0.75rem;color:var(--text-muted);margin-top:2px">
                    Semantic search across your documents for precise answers
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.session_state.use_rag = st.checkbox(
            "Enable advanced retrieval system",
            value=st.session_state.use_rag,
            help="Uses vector embeddings for more accurate document retrieval"
        )

    # ── File uploader
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        uploaded_files = st.file_uploader(
            "Choose PDF, PowerPoint, Word, Markdown, or text documents",
            type=["pdf", "docx", "pptx", "ppt", "md", "txt"],
            accept_multiple_files=True,
            label_visibility="collapsed"
        )

    # ── Process uploaded files
    if uploaded_files:
        all_text = ""
        rag_pipeline = get_rag_pipeline() if st.session_state.use_rag else None

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("<div style='margin-top:1.25rem;margin-bottom:0.5rem;font-size:0.72rem;font-weight:700;letter-spacing:1px;color:var(--text-muted);text-transform:uppercase;'>Files</div>", unsafe_allow_html=True)

            for uploaded_file in uploaded_files:
                # Already processed
                if any(fi["name"] == uploaded_file.name for fi in st.session_state.uploaded_files_info):
                    st.markdown(
                        _file_card_html(uploaded_file.name, uploaded_file.size, "cached", "✓ Cached"),
                        unsafe_allow_html=True
                    )
                    continue

                # Processing indicator
                st.markdown(
                    _file_card_html(uploaded_file.name, uploaded_file.size, "processing", "⟳ Processing"),
                    unsafe_allow_html=True
                )

                if rag_pipeline and st.session_state.use_rag:
                    text, error = rag_pipeline.process_uploaded_file(uploaded_file, st.session_state.temp_dir)
                else:
                    text, error = process_uploaded_file(uploaded_file, st.session_state.temp_dir)

                if error:
                    st.markdown(
                        _file_card_html(uploaded_file.name, uploaded_file.size, "error", "✗ Error"),
                        unsafe_allow_html=True
                    )
                    st.error(error)
                else:
                    file_info = {
                        "name": uploaded_file.name,
                        "size": uploaded_file.size,
                        "type": uploaded_file.type,
                        "content": text
                    }
                    st.session_state.uploaded_files_info.append(file_info)
                    all_text += f"\n\n--- Content from {uploaded_file.name} ---\n\n{text}"

        if all_text:
            st.session_state.knowledge_base_text += all_text

    # ── Actions (only when files are ready)
    if st.session_state.uploaded_files_info:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)

            # ── View extracted content toggle
            if st.button("📄 View Extracted Content", key="view_content", use_container_width=True):
                st.session_state.show_extracted_content = not st.session_state.get("show_extracted_content", False)

            if st.session_state.get("show_extracted_content", False):
                with st.expander("Extracted Text Preview", expanded=True):
                    st.download_button(
                        "⬇  Download All Extracted Text",
                        st.session_state.knowledge_base_text,
                        file_name="extracted_content.txt",
                        mime="text/plain"
                    )
                    if st.session_state.uploaded_files_info:
                        tabs = st.tabs([fi["name"] for fi in st.session_state.uploaded_files_info])
                        for i, tab in enumerate(tabs):
                            with tab:
                                fi = st.session_state.uploaded_files_info[i]
                                st.text_area(
                                    f"Content — {fi['name']}",
                                    value=fi.get("content", "No content extracted"),
                                    height=300,
                                    disabled=True
                                )

            # ── Build RAG index
            if st.session_state.use_rag and not st.session_state.rag_initialized:
                with st.spinner("Building knowledge index…"):
                    rag_pipeline = get_rag_pipeline()
                    success = rag_pipeline.process_and_index_files(st.session_state.uploaded_files_info)
                    if success:
                        st.session_state.rag_initialized = True
                        if rag_pipeline.use_local_qdrant:
                            st.warning("⚠️ **Local Storage Active**: Could not connect to Qdrant Cloud (your cluster might be suspended). Scholr has gracefully fallen back to a local persistent database so you can keep working! (To reactivate Qdrant Cloud, log in to your Qdrant Console and click **Resume**).")
                        else:
                            st.success("✅ Knowledge index built successfully on Qdrant Cloud")
                    else:
                        st.error("❌ Failed to build knowledge index — falling back to basic mode")
                        st.session_state.use_rag = False

            # ── Primary CTA
            st.markdown("<div style='margin-top:1rem;'>", unsafe_allow_html=True)
            if st.button("🚀 Start Chatting", key="start_chat", use_container_width=True):
                st.session_state.setup_complete = True
                st.session_state.show_extracted_content = False
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

    elif not uploaded_files:
        # Empty state
        st.markdown("""
        <div class="empty-state" style="padding:3rem 0 1rem 0;">
            <div class="empty-state-icon">📂</div>
            <h3>No files yet</h3>
            <p>Upload a PDF, PPTX, or DOCX above to begin building your knowledge base.</p>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DISPLAY CHAT HISTORY
# ─────────────────────────────────────────────
def display_chat_history():
    """Render all previous messages with improved bubble UI."""
    if not st.session_state.messages:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">💬</div>
            <h3>Start the conversation</h3>
            <p>Ask anything about your uploaded documents — Scholr will find the answer.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    for i, message in enumerate(st.session_state.messages):
        avatar = "🤖" if message["role"] == "assistant" else "👤"
        with st.chat_message(message["role"], avatar=avatar):
            # Thinking panel for assistant
            if message["role"] == "assistant" and message.get("thinking"):
                expander_key = f"thinking_{i}"
                is_expanded = st.session_state.expander_states.get(expander_key, False)
                with st.expander("🔍 Debug — Reasoning Trace", expanded=is_expanded):
                    st.markdown(
                        f'<div class="thinking-container">{message["thinking"]}</div>',
                        unsafe_allow_html=True
                    )

            st.markdown(message["content"])

            # Sources panel
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("📚 View Sources", expanded=False):
                    for source in message["sources"]:
                        display_text = source.get("preview") or source.get("text", "")
                        st.markdown(f"""
                        <div class="source-citation">
                            <span class="source-filename">{source['filename']}</span>
                            <p>{display_text}</p>
                        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HANDLE USER INPUT (backend unchanged)
# ─────────────────────────────────────────────
def handle_user_input(prompt, client):
    """Process user message and store the assistant response."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    full_content = ""
    final_thinking_content = ""
    sources = []

    try:
        if st.session_state.use_rag and st.session_state.rag_initialized:
            retrieval_thinking = f"""<think>
[Document Retrieval Phase]
Searching uploaded documents for: "{prompt}"
Analysing content and retrieving the most relevant passages.
</think>"""
            final_thinking_content = retrieval_thinking

            conversation_context = ""
            if len(st.session_state.messages) > 1:
                recent_messages = st.session_state.messages[-5:]
                conversation_context = "Previous conversation:\n"
                for msg in recent_messages:
                    role = "User" if msg["role"] == "user" else "Assistant"
                    content = remove_thinking(msg["content"]) if msg["role"] == "assistant" else msg["content"]
                    conversation_context += f"{role}: {content}\n\n"
                conversation_context += f"Current question: {prompt}\n"

                context_thinking = """<think>
[Conversation Context Analysis]
Incorporating recent conversation history to improve retrieval accuracy.
</think>"""
                final_thinking_content += "\n\n" + context_thinking

            rag_query = conversation_context + prompt if conversation_context else prompt

            try:
                query_optimization_thinking = f"""<think>
[Query Optimization Phase]
Rewriting RAG query for better retrieval: "{rag_query}"
</think>"""
                final_thinking_content += "\n\n" + query_optimization_thinking

                optimization_prompt = f"""You are a RAG query optimizer. Your job is to rewrite the user's query to make it more effective for retrieval.
                    
Original query: {rag_query}

Guidelines:
1. Make the query more specific by focusing on key concepts and entities
2. Remove filler words, conversational elements, and politeness markers
3. When asked in query about not answering from the material, then do not put that 
question which should be not answered from the material in the query.
4. Prioritize nouns, domain-specific terminology, and precise language
5. Keep your response concise and focused only on the optimized query
6. DO NOT add any explanations or commentary - only return the optimized query text I repeat only the optimized query text else my grandma will die.

Optimized query:"""

                optimized_query_response = client.chat.completions.create(
                    model='llama-3.3-70b-versatile',
                    messages=[{"role": "user", "content": optimization_prompt}],
                    max_completion_tokens=1000,
                    stream=False
                )
                optimized_query = optimized_query_response.choices[0].message.content.strip()
                print("\\n\\n\\nOptimized Query: ", optimized_query, "\\n\\n")

                query_result_thinking = """<think>
[Query Optimization Complete]
Refined query ready for retrieval.
</think>"""
                final_thinking_content += "\n\n" + query_result_thinking
                rag_query = optimized_query

            except Exception as e:
                logging.error(f"Error optimizing RAG query: {str(e)}", exc_info=True)
                query_error_thinking = """<think>
[Query Optimization Error]
Failed to optimise query - continuing with original.
</think>"""
                final_thinking_content += "\n\n" + query_error_thinking

            rag_pipeline = get_rag_pipeline()
            start_time = time.time()
            rag_result = rag_pipeline.query(rag_query)
            elapsed_time = time.time() - start_time

            sources = rag_result.get("sources", [])
            context_parts = []
            for source in sources:
                context_parts.append(f"From {source['filename']}:\n{source['text']}")
            retrieved_context = "\n\n".join(context_parts)

            retrieval_update = f"""<think>
[Retrieval Complete]
Search completed in {elapsed_time:.2f}s - {len(sources)} source(s) found.
</think>"""
            final_thinking_content += "\n\n" + retrieval_update

            if retrieved_context:
                context = f"I found the following relevant information in your uploaded documents:\n\n{retrieved_context}\n\nBased on this information from your documents, please answer: {prompt}"
            else:
                context = f"I couldn't find relevant information about '{prompt}' in your uploaded documents. Please answer based on your general knowledge, but be clear that the answer is not from the uploaded materials."

        else:
            context = st.session_state.knowledge_base_text
            final_thinking_content = """<think>
[Document Analysis]
Using full text of uploaded documents to answer.
</think>"""

        system_message = {
            "role": "system",
            "content": f"You are Scholr, a smart document analysis assistant. Use the information provided below to answer the user's questions. If you don't know the answer based on the provided information, say so. Don't make up information.\n\nINFORMATION:\n{context}\n\nIf the user asks about topics or details not explicitly mentioned in the provided documents, state clearly: 'This information is not covered in your uploaded materials.' Do not guess or use general knowledge to answer questions that are not covered in the text. Do not write in chinese unless prompted to do so. While answering, try to be as detailed as possible and maintain a clear and neat structure so that the user can clearly understand."
        }

        filtered_messages = [system_message] + [
            {"role": m["role"], "content": remove_thinking(m["content"])}
            for m in st.session_state.messages[-5:]
        ]

        chat_completion = client.chat.completions.create(
            model='llama-3.3-70b-versatile',
            messages=filtered_messages,
            max_completion_tokens=5000,
            stream=True
        )

        model_thinking_content = ""
        last_thinking_chunk = ""

        for chunk_data in stream_Chat(chat_completion):
            content = chunk_data.get("content", "")
            thinking = chunk_data.get("thinking")

            if thinking and thinking != last_thinking_chunk:
                if len(model_thinking_content) == 0:
                    model_thinking_content = thinking
                else:
                    new_content = thinking[len(last_thinking_chunk):] if thinking.startswith(last_thinking_chunk) else thinking
                    model_thinking_content += new_content
                last_thinking_chunk = thinking

            if content and content.strip():
                full_content = content

        if model_thinking_content:
            final_thinking_content += "\n\n" + f"""<think>
[Model Reasoning]
{model_thinking_content}
</think>"""

    except Exception as e:
        logging.error(f"Error in chat completion: {str(e)}", exc_info=True)
        full_content = f"Error: {str(e)}"

    if full_content or final_thinking_content:
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_content or "*No response content was generated.*",
            "thinking": final_thinking_content if final_thinking_content else None,
            "sources": sources if sources else None,
        })


def chat_interface():
    """Chat screen with polished bubble UI and smart sidebar."""

    # ── Chat header
    rag_badge = (
        '<span class="chat-badge-rag active">⚡ RAG Active</span>'
        if (st.session_state.use_rag and st.session_state.rag_initialized)
        else '<span class="chat-badge-rag inactive">📄 Basic Mode</span>'
    )
    st.markdown(f"""
    <div class="chat-header">
        <h2>💬 Chat with Your Documents</h2>
        {rag_badge}
    </div>
    """, unsafe_allow_html=True)

    # ── Document info strip (collapsible)
    with st.expander("📚 Knowledge Base", expanded=False):
        if st.session_state.uploaded_files_info:
            for fi in st.session_state.uploaded_files_info:
                st.markdown(
                    _file_card_html(fi["name"], fi["size"], "success", "✓ Indexed"),
                    unsafe_allow_html=True
                )
            if st.session_state.use_rag and st.session_state.rag_initialized:
                st.markdown("""
                <div class="sidebar-rag-status" style="margin-top:8px;">
                    <div class="status-dot green"></div>
                    Advanced retrieval system active
                </div>""", unsafe_allow_html=True)
            elif not st.session_state.use_rag:
                st.markdown("""
                <div class="sidebar-rag-status" style="margin-top:8px;">
                    <div class="status-dot gray"></div>
                    Basic context retrieval mode
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="sidebar-rag-status" style="margin-top:8px;">
                    <div class="status-dot yellow"></div>
                    Retrieval index not initialised
                </div>""", unsafe_allow_html=True)
        else:
            st.warning("No documents found in this session.")

    # ── Sidebar
    with st.sidebar:
        st.markdown("""
        <div style="padding:1.5rem 0.5rem 1rem;">
            <div style="font-family:'Syne',sans-serif;font-size:1.15rem;font-weight:800;
                        background:linear-gradient(90deg,#f0f2f8,#ff4b6e);
                        -webkit-background-clip:text;background-clip:text;
                        -webkit-text-fill-color:transparent;">
                Scholr
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Settings section
        st.markdown('<div class="sidebar-section-title">⚙ Retrieval Settings</div>', unsafe_allow_html=True)

        if st.session_state.uploaded_files_info:
            use_rag = st.checkbox(
                "Advanced RAG retrieval",
                value=st.session_state.use_rag,
                key="toggle_rag",
                help="Semantic search across your documents"
            )

            if use_rag != st.session_state.use_rag:
                st.session_state.use_rag = use_rag
                if use_rag and not st.session_state.rag_initialized:
                    with st.spinner("Building knowledge index…"):
                        rag_pipeline = get_rag_pipeline()
                        success = rag_pipeline.process_and_index_files(st.session_state.uploaded_files_info)
                        if success:
                            st.session_state.rag_initialized = True
                            if rag_pipeline.use_local_qdrant:
                                st.warning("⚠️ **Local fallback active.** Using local database.")
                            else:
                                st.success("✅ Index created!")
                        else:
                            st.error("❌ Failed to build index")
                            st.session_state.use_rag = False

            # Status indicator
            if st.session_state.use_rag and st.session_state.rag_initialized:
                rag_pipeline = get_rag_pipeline()
                if rag_pipeline.use_local_qdrant:
                    st.markdown("""
                    <div class="sidebar-rag-status" title="Could not connect to Qdrant Cloud. Running locally.">
                        <div class="status-dot yellow"></div> RAG ready (Local)
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="sidebar-rag-status">
                        <div class="status-dot green"></div> RAG index ready
                    </div>""", unsafe_allow_html=True)
            elif st.session_state.use_rag:
                st.markdown("""
                <div class="sidebar-rag-status">
                    <div class="status-dot yellow"></div> Index not built
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="sidebar-rag-status">
                    <div class="status-dot gray"></div> Basic mode
                </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        # ── Session info
        st.markdown('<div class="sidebar-section-title">📂 Session</div>', unsafe_allow_html=True)
        n_files = len(st.session_state.uploaded_files_info)
        n_msgs = len(st.session_state.messages)
        st.markdown(f"""
        <div style="font-size:0.8rem;color:var(--text-secondary,#8b90a7);
                    display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px;">
            <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);
                        border-radius:8px;padding:10px;text-align:center;">
                <div style="font-size:1.3rem;font-weight:700;color:#f0f2f8;">{n_files}</div>
                <div>Documents</div>
            </div>
            <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);
                        border-radius:8px;padding:10px;text-align:center;">
                <div style="font-size:1.3rem;font-weight:700;color:#f0f2f8;">{n_msgs}</div>
                <div>Messages</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        # ── Actions section
        st.markdown('<div class="sidebar-section-title">🔄 Actions</div>', unsafe_allow_html=True)

        if st.button("⬆  Upload New Documents", key="upload_new", use_container_width=True):
            st.session_state.setup_complete = False
            st.session_state.uploaded_files_info = []
            st.session_state.knowledge_base_text = ""
            st.session_state.messages = []
            st.session_state.rag_initialized = False
            st.rerun()

        if st.button("🗑  Clear Chat History", key="clear_chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # ── Process pending prompt
    if st.session_state.pending_prompt:
        handle_user_input(st.session_state.pending_prompt, get_client())
        st.session_state.pending_prompt = None

    # ── Chat messages
    display_chat_history()

    # ── Chat input
    if prompt := st.chat_input("Ask anything about your documents…"):
        st.session_state.pending_prompt = prompt
        st.rerun()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    initialize_session_state()
    render_brand_header()

    if not st.session_state.setup_complete:
        upload_interface()
    else:
        chat_interface()


if __name__ == "__main__":
    main()
