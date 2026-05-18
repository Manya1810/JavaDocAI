"""
app.py — Java Code Summarization Streamlit App
Models : CodeT5 (base / LoRA / QLoRA) · CodeBERT (base / LoRA / QLoRA)
         TinyLLaMA (base / LoRA / QLoRA) · RAG (FAISS)

Run:
    streamlit run app.py
"""

# ─────────────────────────────────────────────────────────────────────────────
# STANDARD LIBRARY
# ─────────────────────────────────────────────────────────────────────────────
import os
import re
import json
import gc
import warnings
import logging

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ─────────────────────────────────────────────────────────────────────────────
# THIRD-PARTY
# ─────────────────────────────────────────────────────────────────────────────
import streamlit as st
import torch
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    EncoderDecoderModel,
    BitsAndBytesConfig,
)
from peft import PeftModel

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  — edit these paths to match your folder layout
# ─────────────────────────────────────────────────────────────────────────────
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
MAX_IN  = 256
MAX_OUT = 64

# HuggingFace model IDs
CODET5_HF_ID    = "Salesforce/codet5-base"
CODEBERT_HF_ID  = "microsoft/codebert-base"
TINYLLAMA_HF_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# ── Local fine-tuned folders (relative to app.py) ────────────────────────────
#   From your screenshot:
#     lora_model/   = CodeT5 LoRA   (saved via trainer.save_model -> full merged weights)
#     qlora_model/  = CodeT5 QLoRA  (saved via trainer.save_model -> full merged weights)
CODET5_LORA_DIR    = "./lora_model"
CODET5_QLORA_DIR   = "./qlora_model"
CODEBERT_LORA_DIR  = "./codebert_lora"
CODEBERT_QLORA_DIR = "./codebert_qlora"
TINYLLAMA_LORA_DIR  = "./tinyllama_lora"
TINYLLAMA_QLORA_DIR = "./tinyllama_qlora"

# ── FAISS indexes ─────────────────────────────────────────────────────────────
FAISS_CT_BIN  = "./faiss_index.bin"
FAISS_CT_META = "./faiss_meta.json"
FAISS_TL_BIN  = "./faiss_index (1).bin"
FAISS_TL_META = "./faiss_meta (1).json"

# TinyLLaMA system prompt (from your notebook)
SYSTEM_PROMPT = (
    "You are a helpful Java code documentation assistant. "
    "Given a Java method, write a concise one-sentence docstring "
    "describing what the method does. Output only the docstring, nothing else."
)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def clean_code(code: str) -> str:
    """Strip Java comments and normalise whitespace."""
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"//.*", "", code)
    return " ".join(code.split())


def _tok(model_id: str, **kwargs):
    """
    Load tokenizer with use_fast=False.
    This is the fix for:
        TypeError: Input must be a List[Union[str, AddedToken]]
    which occurs on Python 3.13 with the Rust-based fast tokenizer.
    """
    return AutoTokenizer.from_pretrained(model_id, use_fast=False, **kwargs)


def _bnb():
    """4-bit quantisation config for QLoRA (GPU only)."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def _is_peft_dir(path: str) -> bool:
    """True if folder contains a PEFT adapter_config.json (not merged weights)."""
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


# ─────────────────────────────────────────────────────────────────────────────
# SENTENCE ENCODER  (shared, cached once)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading sentence encoder…")
def load_encoder():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ─────────────────────────────────────────────────────────────────────────────
# FAISS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading FAISS index…")
def load_faiss(bin_path: str, meta_path: str):
    if not os.path.exists(bin_path) or not os.path.exists(meta_path):
        return None, []
    idx = faiss.read_index(bin_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return idx, meta


def retrieve(code: str, idx, meta: list, encoder, k: int = 3) -> list:
    if idx is None or not meta:
        return []
    vec = encoder.encode([code[:512]], convert_to_numpy=True).astype("float32")
    _, I = idx.search(vec, k)
    return [meta[i] for i in I[0] if 0 <= i < len(meta)]


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADERS
# ─────────────────────────────────────────────────────────────────────────────

# ── CodeT5 base ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading CodeT5 base…")
def load_ct5_base():
    tok   = _tok(CODET5_HF_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        CODET5_HF_ID, torch_dtype=torch.float32
    ).to(DEVICE)
    model.eval()
    return tok, model


# ── CodeT5 LoRA ───────────────────────────────────────────────────────────────
# Your notebook used trainer.save_model() which saves MERGED full weights,
# not a PEFT adapter. So we load it as a plain AutoModelForSeq2SeqLM.
# If it was saved as a PEFT adapter (has adapter_config.json), we handle that too.
@st.cache_resource(show_spinner="Loading CodeT5 + LoRA…")
def load_ct5_lora():
    if not os.path.isdir(CODET5_LORA_DIR):
        return None, None
    # Load tokenizer: try from saved dir first (trainer.save_pretrained saves it there)
    try:
        tok = _tok(CODET5_LORA_DIR)
    except Exception:
        tok = _tok(CODET5_HF_ID)

    if _is_peft_dir(CODET5_LORA_DIR):
        base  = AutoModelForSeq2SeqLM.from_pretrained(CODET5_HF_ID, torch_dtype=torch.float32)
        model = PeftModel.from_pretrained(base, CODET5_LORA_DIR).to(DEVICE)
    else:
        # Merged full weights — load directly
        model = AutoModelForSeq2SeqLM.from_pretrained(
            CODET5_LORA_DIR, torch_dtype=torch.float32
        ).to(DEVICE)
    model.eval()
    return tok, model


# ── CodeT5 QLoRA ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading CodeT5 + QLoRA…")
def load_ct5_qlora():
    if not os.path.isdir(CODET5_QLORA_DIR):
        return None, None
    try:
        tok = _tok(CODET5_QLORA_DIR)
    except Exception:
        tok = _tok(CODET5_HF_ID)

    if _is_peft_dir(CODET5_QLORA_DIR):
        if DEVICE == "cuda":
            base = AutoModelForSeq2SeqLM.from_pretrained(
                CODET5_HF_ID, quantization_config=_bnb(), device_map="auto"
            )
        else:
            base = AutoModelForSeq2SeqLM.from_pretrained(
                CODET5_HF_ID, torch_dtype=torch.float32
            ).to(DEVICE)
        model = PeftModel.from_pretrained(base, CODET5_QLORA_DIR)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            CODET5_QLORA_DIR, torch_dtype=torch.float32
        ).to(DEVICE)
    model.eval()
    return tok, model


# ── CodeBERT helpers ──────────────────────────────────────────────────────────
def _configure_cb(model, tok):
    model.config.decoder_start_token_id = tok.cls_token_id
    model.config.eos_token_id           = tok.sep_token_id
    model.config.pad_token_id           = tok.pad_token_id
    model.config.vocab_size             = model.config.encoder.vocab_size
    # Do NOT set generation params on model.config (transformers 5.x raises ValueError)
    # They are passed directly to model.generate() instead


# ── CodeBERT base ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading CodeBERT base…")
def load_cb_base():
    tok = _tok(CODEBERT_HF_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        CODEBERT_HF_ID, CODEBERT_HF_ID
    )
    _configure_cb(model, tok)
    model = model.to(DEVICE)
    model.eval()
    return tok, model


# ── CodeBERT LoRA ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading CodeBERT + LoRA…")
def load_cb_lora():
    if not os.path.isdir(CODEBERT_LORA_DIR):
        return None, None
    tok = _tok(CODEBERT_HF_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = EncoderDecoderModel.from_encoder_decoder_pretrained(
        CODEBERT_HF_ID, CODEBERT_HF_ID
    )
    _configure_cb(base, tok)
    if _is_peft_dir(CODEBERT_LORA_DIR):
        model = PeftModel.from_pretrained(base, CODEBERT_LORA_DIR).to(DEVICE)
    else:
        model = base.to(DEVICE)
    model.eval()
    return tok, model


# ── CodeBERT QLoRA ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading CodeBERT + QLoRA…")
def load_cb_qlora():
    if not os.path.isdir(CODEBERT_QLORA_DIR):
        return None, None
    tok = _tok(CODEBERT_HF_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = EncoderDecoderModel.from_encoder_decoder_pretrained(
        CODEBERT_HF_ID, CODEBERT_HF_ID
    )
    _configure_cb(base, tok)
    if _is_peft_dir(CODEBERT_QLORA_DIR):
        model = PeftModel.from_pretrained(base, CODEBERT_QLORA_DIR).to(DEVICE)
    else:
        model = base.to(DEVICE)
    model.eval()
    return tok, model


# ── TinyLlama base ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading TinyLlama base…")
def load_tl_base():
    tok = _tok(TINYLLAMA_HF_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        TINYLLAMA_HF_ID,
        torch_dtype=dtype,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    if DEVICE == "cpu":
        model = model.to(DEVICE)
    model.eval()
    return tok, model


# ── TinyLlama LoRA ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading TinyLlama + LoRA…")
def load_tl_lora():
    if not os.path.isdir(TINYLLAMA_LORA_DIR):
        return None, None
    tok = _tok(TINYLLAMA_HF_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32

    if _is_peft_dir(TINYLLAMA_LORA_DIR):
        base  = AutoModelForCausalLM.from_pretrained(
            TINYLLAMA_HF_ID, torch_dtype=dtype,
            device_map="auto" if DEVICE == "cuda" else None,
        )
        model = PeftModel.from_pretrained(base, TINYLLAMA_LORA_DIR)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            TINYLLAMA_LORA_DIR, torch_dtype=dtype,
            device_map="auto" if DEVICE == "cuda" else None,
        )
    if DEVICE == "cpu":
        model = model.to(DEVICE)
    model.eval()
    return tok, model


# ── TinyLlama QLoRA ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading TinyLlama + QLoRA…")
def load_tl_qlora():
    if not os.path.isdir(TINYLLAMA_QLORA_DIR):
        return None, None
    tok = _tok(TINYLLAMA_HF_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    if DEVICE == "cuda":
        base = AutoModelForCausalLM.from_pretrained(
            TINYLLAMA_HF_ID, quantization_config=_bnb(), device_map="auto"
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            TINYLLAMA_HF_ID, torch_dtype=torch.float32
        ).to(DEVICE)

    if _is_peft_dir(TINYLLAMA_QLORA_DIR):
        model = PeftModel.from_pretrained(base, TINYLLAMA_QLORA_DIR)
    else:
        model = base
    model.eval()
    return tok, model


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE  — mirrors notebook gen() / tl_generate() exactly
# ─────────────────────────────────────────────────────────────────────────────

def seq2seq_gen(tok, model, prompt: str, max_new: int = MAX_OUT) -> str:
    """CodeT5 / CodeBERT encoder-decoder generation."""
    inputs = tok(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_IN,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
    return tok.decode(out[0], skip_special_tokens=True).strip()


def tl_gen(tok, model, code: str, context: list = None, max_new: int = MAX_OUT) -> str:
    """TinyLlama chat-template generation (with optional RAG context)."""
    if context:
        shots = ""
        for i, ex in enumerate(context[:2], 1):
            summ = ex.get("summary", ex.get("docstring", ""))
            shots += (
                f"Example {i}:\n"
                f"Code: {ex.get('code', '')[:200]}\n"
                f"Docstring: {summ}\n\n"
            )
        user_msg = f"{shots}Now generate the docstring for:\nCode: {code}\nDocstring:"
    else:
        user_msg = f"Generate a docstring for this Java method:\n{code}\nDocstring:"

    messages  = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]
    prompt    = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs    = tok(prompt, return_tensors="pt", truncation=True, max_length=MAX_IN + 256)
    input_len = inputs["input_ids"].shape[1]
    inputs    = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen_tokens = out[0][input_len:]
    text = tok.decode(gen_tokens, skip_special_tokens=True).strip()
    return text.split("\n")[0].strip()


def ct5_rag_gen(tok, model, code: str, context: list) -> str:
    """CodeT5 + RAG: prepend retrieved docstrings as context (matches notebook rag_pred)."""
    ctx_str = "\n".join(
        ex.get("docstring", ex.get("summary", "")) for ex in context[:3]
    )
    prompt = (
        "Summarize the Java code using context:\n\n"
        f"Context:\n{ctx_str}\n\n"
        f"Code:\n{code}"
    )
    return seq2seq_gen(tok, model, prompt)


# ─────────────────────────────────────────────────────────────────────────────
# UI COMPONENTS
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {
    "CodeT5 + RAG":       "#2196F3",
    "TinyLLaMA + RAG":    "#9C27B0",
    "CodeT5 (Base)":      "#4CAF50",
    "CodeBERT (Base)":    "#FF9800",
    "TinyLLaMA (Base)":   "#F44336",
    "CodeT5 + LoRA":      "#00BCD4",
    "CodeT5 + QLoRA":     "#3F51B5",
    "CodeBERT + LoRA":    "#8BC34A",
    "CodeBERT + QLoRA":   "#FF5722",
    "TinyLLaMA + LoRA":   "#795548",
    "TinyLLaMA + QLoRA":  "#607D8B",
}


def result_card(name: str, summary: str):
    color = COLORS.get(name, "#555")
    st.markdown(
        f"""<div style="border-left:4px solid {color};padding:12px 16px;
                        border-radius:6px;background:#f8f9fa;margin-bottom:10px;">
            <div style="font-size:.75rem;font-weight:700;color:{color};
                        text-transform:uppercase;letter-spacing:.06em;margin-bottom:5px;">
                {name}
            </div>
            <div style="font-size:1rem;color:#212529;line-height:1.5;">{summary}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def show_context(ctx: list, label: str = "Retrieved Context"):
    if not ctx:
        st.info("No FAISS context available — index file not found.")
        return
    with st.expander(f"🔍 {label} ({len(ctx)} snippets)", expanded=False):
        for i, ex in enumerate(ctx, 1):
            summ = ex.get("docstring", ex.get("summary", ""))
            st.markdown(f"**Snippet {i}**")
            st.code(ex.get("code", "")[:300], language="java")
            st.caption(f"Reference: {summ}")
            if i < len(ctx):
                st.divider()


def missing_warning(path: str, name: str):
    st.warning(
        f"⚠️ **{name}** not found at `{path}`. "
        "Update the path constant at the top of app.py."
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Java Code Summarizer",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main .block-container{max-width:1280px;padding-top:1.8rem}
    h1{font-size:1.9rem!important}
    .stTabs [data-baseweb="tab"]{font-size:.93rem;font-weight:600;padding:8px 18px}
    .stTextArea textarea{font-family:'Courier New',monospace;font-size:.85rem}
    .stButton>button{border-radius:7px;font-weight:600}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ☕ Java Summarizer")
    st.caption(f"Device: **{DEVICE.upper()}**")
    st.divider()

    st.markdown("### ⚙️ Settings")
    k_ctx   = st.slider("RAG context snippets (k)", 1, 5, 3)
    max_out = st.slider("Max output tokens", 20, 128, MAX_OUT)

    st.divider()
    st.markdown("### 📁 Model Status")
    checks = [
        ("lora_model",      CODET5_LORA_DIR),
        ("qlora_model",     CODET5_QLORA_DIR),
        ("codebert_lora",   CODEBERT_LORA_DIR),
        ("codebert_qlora",  CODEBERT_QLORA_DIR),
        ("tinyllama_lora",  TINYLLAMA_LORA_DIR),
        ("tinyllama_qlora", TINYLLAMA_QLORA_DIR),
        ("faiss_index.bin", FAISS_CT_BIN),
        ("faiss (TL).bin",  FAISS_TL_BIN),
    ]
    for label, path in checks:
        icon = "✅" if os.path.exists(path) else "❌"
        st.markdown(f"{icon} `{label}`")

    st.divider()
    if st.button("🗑️ Clear GPU cache"):
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        st.success("Cache cleared.")


# ─────────────────────────────────────────────────────────────────────────────
# HEADER + INPUT
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("## ☕ Java Code Summarization")
st.markdown(
    "Paste a **Java method** below, pick a tab, and click **Run** "
    "to generate its docstring."
)

DEFAULT_CODE = """\
public int binarySearch(int[] arr, int target) {
    int left = 0, right = arr.length - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) return mid;
        else if (arr[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return -1;
}"""

java_input = st.text_area(
    "Java method",
    value=DEFAULT_CODE,
    height=220,
    label_visibility="collapsed",
)
cleaned = clean_code(java_input.strip())
st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────

tab_rag, tab_base, tab_peft = st.tabs([
    "🔎 RAG Models",
    "🧠 Base Models",
    "⚡ LoRA / QLoRA Models",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — RAG
# ═══════════════════════════════════════════════════════════════════════════════
with tab_rag:
    st.markdown("### 🔎 Retrieval-Augmented Generation")
    st.caption(
        "Each model retrieves the most similar Java snippets from its FAISS index "
        "and uses them as few-shot context before generating."
    )

    run_rag_both = st.button(
        "▶ Run Both RAG Models Side-by-Side", key="rag_both", type="primary"
    )
    st.divider()

    col_ct_rag, col_tl_rag = st.columns(2)

    # ── CodeT5 + RAG ──────────────────────────────────────────────────────────
    with col_ct_rag:
        st.markdown("#### CodeT5 + RAG")
        run_ct_rag = st.button("▶ Run CodeT5 + RAG", key="ct_rag")

        if run_ct_rag or run_rag_both:
            if not cleaned:
                st.warning("Please enter a Java method above.")
            else:
                enc = load_encoder()
                idx, meta = load_faiss(FAISS_CT_BIN, FAISS_CT_META)
                ctx = retrieve(cleaned, idx, meta, enc, k=k_ctx)
                tok, model = load_ct5_base()
                if model is not None:
                    with st.spinner("Generating…"):
                        summary = ct5_rag_gen(tok, model, cleaned, ctx)
                    result_card("CodeT5 + RAG", summary)
                    show_context(ctx, "CodeT5 FAISS Context")

    # ── TinyLLaMA + RAG ───────────────────────────────────────────────────────
    with col_tl_rag:
        st.markdown("#### TinyLLaMA + RAG")
        run_tl_rag = st.button("▶ Run TinyLLaMA + RAG", key="tl_rag")

        if run_tl_rag or run_rag_both:
            if not cleaned:
                st.warning("Please enter a Java method above.")
            else:
                enc = load_encoder()
                idx, meta = load_faiss(FAISS_TL_BIN, FAISS_TL_META)
                ctx = retrieve(cleaned, idx, meta, enc, k=k_ctx)
                tok, model = load_tl_base()
                if model is not None:
                    with st.spinner("Generating…"):
                        summary = tl_gen(tok, model, cleaned, context=ctx, max_new=max_out)
                    result_card("TinyLLaMA + RAG", summary)
                    show_context(ctx, "TinyLLaMA FAISS Context")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BASE MODELS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_base:
    st.markdown("### 🧠 Base Models — Zero-Shot")
    st.caption("No fine-tuning, no RAG. Pure zero-shot generation from each backbone.")

    run_all_base = st.button(
        "▶ Run All 3 Base Models", key="all_base", type="primary"
    )
    st.divider()

    col_b1, col_b2, col_b3 = st.columns(3)

    with col_b1:
        st.markdown("#### CodeT5")
        run_ct_base = st.button("▶ Run", key="ct_base")
        if run_ct_base or run_all_base:
            if not cleaned:
                st.warning("No input.")
            else:
                tok, model = load_ct5_base()
                if model:
                    with st.spinner("Generating…"):
                        s = seq2seq_gen(tok, model, "summarize: " + cleaned, max_new=max_out)
                    result_card("CodeT5 (Base)", s)

    with col_b2:
        st.markdown("#### CodeBERT")
        run_cb_base = st.button("▶ Run", key="cb_base")
        if run_cb_base or run_all_base:
            if not cleaned:
                st.warning("No input.")
            else:
                tok, model = load_cb_base()
                if model:
                    with st.spinner("Generating…"):
                        s = seq2seq_gen(tok, model, cleaned, max_new=max_out)
                    result_card("CodeBERT (Base)", s)

    with col_b3:
        st.markdown("#### TinyLLaMA")
        run_tl_base = st.button("▶ Run", key="tl_base")
        if run_tl_base or run_all_base:
            if not cleaned:
                st.warning("No input.")
            else:
                tok, model = load_tl_base()
                if model:
                    with st.spinner("Generating…"):
                        s = tl_gen(tok, model, cleaned, max_new=max_out)
                    result_card("TinyLLaMA (Base)", s)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — LoRA / QLoRA
# ═══════════════════════════════════════════════════════════════════════════════
with tab_peft:
    st.markdown("### ⚡ Fine-Tuned Models — LoRA & QLoRA")
    st.caption(
        "LoRA: rank-8 adapters on frozen float32 base. "
        "QLoRA: 4-bit quantised base + LoRA adapters. "
        "lora_model/ and qlora_model/ = CodeT5 fine-tunes."
    )

    run_all_peft = st.button(
        "▶ Run All 6 Fine-Tuned Models", key="all_peft", type="primary"
    )
    st.divider()

    # ── CodeT5 ────────────────────────────────────────────────────────────────
    st.markdown("#### CodeT5 Fine-Tuned")
    cc1, cc2 = st.columns(2)

    with cc1:
        st.markdown("**CodeT5 + LoRA** *(lora_model/)*")
        run_ct_lora = st.button("▶ Run", key="ct_lora")
        if run_ct_lora or run_all_peft:
            if not cleaned:
                st.warning("No input.")
            elif not os.path.isdir(CODET5_LORA_DIR):
                missing_warning(CODET5_LORA_DIR, "CodeT5 LoRA")
            else:
                tok, model = load_ct5_lora()
                if model:
                    with st.spinner("Generating…"):
                        s = seq2seq_gen(tok, model, "summarize: " + cleaned, max_new=max_out)
                    result_card("CodeT5 + LoRA", s)

    with cc2:
        st.markdown("**CodeT5 + QLoRA** *(qlora_model/)*")
        run_ct_qlora = st.button("▶ Run", key="ct_qlora")
        if run_ct_qlora or run_all_peft:
            if not cleaned:
                st.warning("No input.")
            elif not os.path.isdir(CODET5_QLORA_DIR):
                missing_warning(CODET5_QLORA_DIR, "CodeT5 QLoRA")
            else:
                tok, model = load_ct5_qlora()
                if model:
                    with st.spinner("Generating…"):
                        s = seq2seq_gen(tok, model, "summarize: " + cleaned, max_new=max_out)
                    result_card("CodeT5 + QLoRA", s)

    st.divider()

    # ── CodeBERT ──────────────────────────────────────────────────────────────
    st.markdown("#### CodeBERT Fine-Tuned")
    bc1, bc2 = st.columns(2)

    with bc1:
        st.markdown("**CodeBERT + LoRA**")
        run_cb_lora = st.button("▶ Run", key="cb_lora")
        if run_cb_lora or run_all_peft:
            if not cleaned:
                st.warning("No input.")
            elif not os.path.isdir(CODEBERT_LORA_DIR):
                missing_warning(CODEBERT_LORA_DIR, "CodeBERT LoRA")
            else:
                tok, model = load_cb_lora()
                if model:
                    with st.spinner("Generating…"):
                        s = seq2seq_gen(tok, model, cleaned, max_new=max_out)
                    result_card("CodeBERT + LoRA", s)

    with bc2:
        st.markdown("**CodeBERT + QLoRA**")
        run_cb_qlora = st.button("▶ Run", key="cb_qlora")
        if run_cb_qlora or run_all_peft:
            if not cleaned:
                st.warning("No input.")
            elif not os.path.isdir(CODEBERT_QLORA_DIR):
                missing_warning(CODEBERT_QLORA_DIR, "CodeBERT QLoRA")
            else:
                tok, model = load_cb_qlora()
                if model:
                    with st.spinner("Generating…"):
                        s = seq2seq_gen(tok, model, cleaned, max_new=max_out)
                    result_card("CodeBERT + QLoRA", s)

    st.divider()

    # ── TinyLlama ─────────────────────────────────────────────────────────────
    st.markdown("#### TinyLLaMA Fine-Tuned")
    tc1, tc2 = st.columns(2)

    with tc1:
        st.markdown("**TinyLLaMA + LoRA**")
        run_tl_lora = st.button("▶ Run", key="tl_lora")
        if run_tl_lora or run_all_peft:
            if not cleaned:
                st.warning("No input.")
            elif not os.path.isdir(TINYLLAMA_LORA_DIR):
                missing_warning(TINYLLAMA_LORA_DIR, "TinyLLaMA LoRA")
            else:
                tok, model = load_tl_lora()
                if model:
                    with st.spinner("Generating…"):
                        s = tl_gen(tok, model, cleaned, max_new=max_out)
                    result_card("TinyLLaMA + LoRA", s)

    with tc2:
        st.markdown("**TinyLLaMA + QLoRA**")
        run_tl_qlora = st.button("▶ Run", key="tl_qlora")
        if run_tl_qlora or run_all_peft:
            if not cleaned:
                st.warning("No input.")
            elif not os.path.isdir(TINYLLAMA_QLORA_DIR):
                missing_warning(TINYLLAMA_QLORA_DIR, "TinyLLaMA QLoRA")
            else:
                tok, model = load_tl_qlora()
                if model:
                    with st.spinner("Generating…"):
                        s = tl_gen(tok, model, cleaned, max_new=max_out)
                    result_card("TinyLLaMA + QLoRA", s)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center;color:#aaa;font-size:.78rem;'>"
    "Java Code Summarizer · CodeT5 · CodeBERT · TinyLLaMA · LoRA · QLoRA · FAISS RAG"
    "</div>",
    unsafe_allow_html=True,
)