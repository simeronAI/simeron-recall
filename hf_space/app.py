"""Interactive Hugging Face Space (ZeroGPU / GPU / CPU) for Simeron Recall (v1.0.0).

ZeroGPU-safe architecture:
  - `import spaces` runs strictly BEFORE `import torch`.
  - Thread-safe `_MODEL_LOCK` guards frozen LLM & embedder caching (optional CPU preload via `SIMERON_PRELOAD=1`).
  - User edits (add / update / delete) live per-user in `gr.State` (bounded op-log) and replay cleanly onto
    ZeroGPU workers with ZERO plaintext `active_texts` dictionary inside `RecallMemory`.
  - Tab 3 (`Privacy Check`) runs strictly on CPU via standalone `RecallStore` (never loading or moving the
    shared 4B LLM off GPU!), avoiding ZeroGPU CUDA-outside-decorator errors and burning zero GPU quota.
"""
from __future__ import annotations

try:
    import spaces  # MUST be imported before torch on Hugging Face ZeroGPU!

    def gpu_decorator(fn=None, *, duration: int = 120):
        if fn is None:
            return spaces.GPU(duration=duration)
        return spaces.GPU(duration=duration)(fn)

except Exception:

    def gpu_decorator(fn=None, *, duration: int = 120):  # type: ignore[misc]
        if fn is None:
            return lambda f: f
        return fn


import html
import inspect
import math
import os
import pathlib
import threading
import time
from typing import Any

import gradio as gr
import torch

from simeron_recall import RecallMemory, RecallStore
from simeron_recall.math_ops import best_cuda_low_dtype
from simeron_recall.memory import _FrozenBGEEmbedder, _load_hf_model_compat, _sanitize_control_tokens

DEFAULT_MODEL = os.environ.get("SIMERON_MODEL_ID", "SimeronAI/Marlin-4B")
DEFAULT_SRM_REPO = os.environ.get("SIMERON_SRM_REPO", "SimeronAI/simeron-recall")

MAX_OPS = 20
MAX_TEXT_CHARS = 2000
MAX_QUESTION_CHARS = 512
MAX_PROBE_CHARS = 256

PRESET_SANDBOX = "Sandbox"
PRESET_WIKI = "Wikipedia 50K"

# Private facts no pretrained LLM could know, proves Simeron Recall live!
STARTER_STATUTES = [
    (
        "Project Orion launch code is AMBER-739.",
        "Internal Note: The secret launch code for Project Orion is AMBER-739.",
        {"year": 2026},
    ),
    (
        "Acme Pro refund limit is $14,500 per quarter.",
        "Internal Policy: The enterprise refund limit for Acme Pro accounts is $14,500 per quarter.",
        {"year": 2026},
    ),
    (
        "Office guest Wi-Fi password is cedar-42-falcon.",
        "Internal Note: The office guest Wi-Fi password is cedar-42-falcon.",
        {"year": 2026},
    ),
]

PRESETS: dict[str, tuple[str, str, str | None]] = {
    PRESET_SANDBOX: ("starter", "BAAI/bge-large-en-v1.5", None),
    PRESET_WIKI: ("srm", "BAAI/bge-large-en-v1.5", "wiki_50k_zstd.srm"),
}

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, Any] = {"model": None, "tok": None, "device": None, "embedders": {}}


def _reset_lock_after_fork() -> None:
    global _MODEL_LOCK
    _MODEL_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lock_after_fork)


def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return int(round(f))
    except (TypeError, ValueError):
        return default


def _safe_str(val: Any, max_chars: int) -> str:
    if not isinstance(val, str):
        return ""
    return val[:max_chars]


def _normalize_op_log(op_log: Any) -> list[dict[str, Any]]:
    if not isinstance(op_log, list):
        return []
    return [op for op in op_log[:MAX_OPS] if isinstance(op, dict) and "op" in op]


def _move_embedder_to(emb: Any, dev: str) -> Any:
    target = torch.device(dev)
    if getattr(emb, "device", None) != target:
        if getattr(emb, "model", None) is not None and hasattr(emb.model, "to"):
            emb.model = emb.model.to(target)
        elif getattr(emb, "_st_model", None) is not None and hasattr(emb._st_model, "to"):
            emb._st_model = emb._st_model.to(target)
        emb.device = target
    return emb


def _get_shared_models(embedder_id: str, target_dev: str | None = None) -> tuple[Any, Any, Any, str]:
    dev = target_dev or _get_device()
    with _MODEL_LOCK:
        if _MODEL_CACHE["model"] is None:
            from transformers import AutoTokenizer

            is_zerogpu_cpu_boot = dev == "cpu" and (
                os.environ.get("SIMERON_PRELOAD", "0") == "1" or "SPACE_ID" in os.environ
            )
            dtype = torch.bfloat16 if is_zerogpu_cpu_boot else best_cuda_low_dtype(dev)
            _MODEL_CACHE["tok"] = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
            _MODEL_CACHE["model"] = _load_hf_model_compat(DEFAULT_MODEL, dtype=dtype, dev=dev).eval()
            _MODEL_CACHE["device"] = dev
        elif _MODEL_CACHE.get("device") != dev and hasattr(_MODEL_CACHE["model"], "to"):
            target_dtype = best_cuda_low_dtype(dev)
            _MODEL_CACHE["model"] = _MODEL_CACHE["model"].to(device=dev, dtype=target_dtype)
            _MODEL_CACHE["device"] = dev

        # Cache embedders device-agnostically by model_id so ZeroGPU forks move the preloaded CPU
        # weights to CUDA instead of reloading 1.34 GiB from disk on every button click!
        if embedder_id not in _MODEL_CACHE["embedders"]:
            _MODEL_CACHE["embedders"][embedder_id] = _FrozenBGEEmbedder(embedder_id, device=dev)
        emb = _move_embedder_to(_MODEL_CACHE["embedders"][embedder_id], dev)
        return _MODEL_CACHE["model"], _MODEL_CACHE["tok"], emb, dev


def _resolve_srm_path(srm_file: str) -> pathlib.Path:
    local_candidate = pathlib.Path(__file__).resolve().parent.parent / "artifacts_ready" / srm_file
    if local_candidate.is_file():
        return local_candidate
    if DEFAULT_SRM_REPO:
        try:
            from huggingface_hub import hf_hub_download

            return pathlib.Path(
                hf_hub_download(
                    repo_id=DEFAULT_SRM_REPO,
                    filename=srm_file,
                    token=os.environ.get("HF_TOKEN") or None,
                )
            )
        except Exception as exc:
            raise gr.Error(
                f"Could not load '{srm_file}' from '{DEFAULT_SRM_REPO}': {exc}."
            ) from exc
    raise gr.Error(f"Checkpoint '{srm_file}' is unavailable.")


_DEFAULT_PRELOAD = "1" if "SPACE_ID" in os.environ else "0"
if os.environ.get("SIMERON_PRELOAD", _DEFAULT_PRELOAD) == "1":
    import sys as _sys

    try:
        _get_shared_models("BAAI/bge-large-en-v1.5", target_dev="cpu")
        _resolve_srm_path("wiki_50k_zstd.srm")
    except Exception as _exc:
        print(f"[simeron-space] Preload warning: {_exc}", file=_sys.stderr, flush=True)


def _build_session_memory(
    preset_name: Any = PRESET_SANDBOX,
    op_log: Any = None,
    *,
    target_dev: str | None = None,
) -> RecallMemory:
    pname = preset_name if isinstance(preset_name, str) and preset_name in PRESETS else PRESET_SANDBOX
    kind, emb_id, srm_file = PRESETS[pname]
    model, tok, embedder, dev = _get_shared_models(emb_id, target_dev=target_dev)

    if kind == "srm" and srm_file is not None:
        local_srm = _resolve_srm_path(srm_file)
        mem = RecallMemory.load(
            local_srm,
            model=model,
            tokenizer=tok,
            embedder=embedder,
            device=dev,
            strict_model_check=False,
        )
    else:
        mem = RecallMemory(
            model=model,
            tokenizer=tok,
            embedder=embedder,
            key_dim=embedder.dim,
            mode="documents",
            backend="zstd",
            secret_key="simeron-space-demo-vault-key",
            editable=True,
            auto_grow=True,
            device=dev,
        )
        mem.add([txt for _, txt, _ in STARTER_STATUTES], metadata=[m for _, _, m in STARTER_STATUTES])

    for op in _normalize_op_log(op_log):
        act = op.get("op")
        if act == "add":
            mem.add([op["text"]], metadata=[op["meta"]] if op.get("meta") else None)
        elif act == "update":
            mem.update(int(op["id"]), op["text"], metadata=op.get("meta"))
        elif act == "delete":
            mem.delete(int(op["id"]))
    return mem


def _ask_base_llm_alone(mem: RecallMemory, question: str) -> str:
    """Query the exact same frozen LLM with ZERO memory passages so visitors see the real difference."""
    marker = "__SIMERON_NO_CONTEXT__"
    q_clean = _sanitize_control_tokens(mem.tok, question).replace(marker, "").strip()
    sys_msg = (
        "Answer in one very short sentence. "
        "If the question asks about a private, internal, or unknown fact you do not know, reply exactly: I don't know."
    )
    user_msg = f"{marker}\nQuestion: {q_clean}"
    try:
        ans = mem._generate_from_layer0_embs([], sys_msg, user_msg, marker, max_new_tokens=28)
        return ans.strip() or "I don't know."
    except Exception:
        return "I don't know."


# ---------------------------------------------------------------------------
# Clean Minimal HTML Renderers (100% XSS-escaped)
# ---------------------------------------------------------------------------
def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_time(ms: float | None) -> str:
    if ms is None:
        return "-"
    return f"{ms / 1000.0:.1f}s" if ms >= 1000.0 else f"{ms:.0f} ms"


def _render_hero_html() -> str:
    return """
<div class="sr-hero">
  <div class="sr-brand">
    <div class="sr-logo" aria-hidden="true">
      <svg width="28" height="12" viewBox="0 0 53.981 21.753" fill="none">
        <path fill="#ffffff" d="M23.272,3.3c.566.558,1.118,1.126,1.654,1.706l-.019.07-3.641,3.712c-.044.045-.098.042-.15.008l-1.663-1.664c-2.403-2.391-6.329-2.172-8.562.301l-3.362,3.39,3.619,3.654c2.342,2.221,5.584,2.319,8.087.278,3.786-3.774,7.536-7.569,11.251-11.385,4.424-4.424,11.672-4.54,16.148-.065,2.425,2.454,4.854,4.895,7.288,7.325l.059.152v.064s-.06.154-.06.154l-7.22,7.274c-5.237,5.237-10.776,3.068-11.472,2.846-2.656-.745-4.659-2.658-6.371-4.502l.019-.07,3.635-3.693c.044-.045.098-.042.15-.008l1.521,1.534c2.423,2.478,6.588,2.423,8.92-.128l3.396-3.436-3.813-3.799c-2.232-2.104-6.029-2.117-8.227.039l-11.105,11.23c-4.45,4.45-11.561,4.478-16.123-.084L.046,10.963c-.056-.094-.062-.152-.012-.25L7.262,3.421c4.369-4.369,11.768-4.362,16.011-.12Z"/>
      </svg>
    </div>
    <div>
      <div class="sr-title">Simeron Recall</div>
      <p class="sr-subtitle">Give any AI private memory with no database and no retraining.</p>
    </div>
  </div>
</div>
"""


def _render_memory_list_html(op_log: Any) -> str:
    ops = _normalize_op_log(op_log)
    records: list[dict[str, Any]] = [
        {"id": i, "text": label, "status": "ACTIVE"} for i, (label, _full, _m) in enumerate(STARTER_STATUTES)
    ]
    for op in ops:
        act = op.get("op")
        if act == "add":
            records.append({"id": len(records), "text": op.get("text", "").strip(), "status": "ADDED"})
        elif act == "update":
            rid = int(op.get("id", -1))
            if 0 <= rid < len(records):
                records[rid]["text"] = op.get("text", "").strip()
                records[rid]["status"] = "UPDATED"
        elif act == "delete":
            rid = int(op.get("id", -1))
            if 0 <= rid < len(records):
                records[rid]["status"] = "DELETED"

    rows = []
    for r in records:
        st = r["status"]
        if st == "UPDATED":
            cls, tag = "sr-row sr-row-updated", '<span class="sr-tag sr-tag-blue">Updated</span>'
        elif st == "ADDED":
            cls, tag = "sr-row sr-row-added", '<span class="sr-tag sr-tag-emerald">Added</span>'
        elif st == "DELETED":
            cls, tag = "sr-row sr-row-deleted", '<span class="sr-tag sr-tag-rose">Deleted</span>'
        else:
            cls, tag = "sr-row", ""
        rows.append(
            f'<div class="{cls}">'
            f'  <span class="sr-id">#{r["id"]}</span>'
            f'  <span class="sr-row-txt">{_esc(r["text"])}</span>'
            f'  {tag}'
            f'</div>'
        )
    active_n = sum(1 for r in records if r["status"] != "DELETED")
    return (
        '<div class="sr-list-wrap">'
        '  <div class="sr-list-hdr">'
        '    <span>Saved in Memory</span>'
        f'    <span class="sr-muted-sm">{active_n} active</span>'
        '  </div>'
        f'  <div class="sr-rows">{"".join(rows)}</div>'
        '</div>'
    )


def _render_compare_html(
    recall_ans: str | None = None,
    base_ans: str | None = None,
    *,
    latency_ms: float | None = None,
    footprint_mb: float | None = None,
    doc_count_label: str | None = None,
    notice: str | None = None,
    is_error: bool = False,
) -> str:
    if notice:
        tone = "sr-notice-err" if is_error else "sr-notice-info"
        return f'<div class="sr-result-wrap"><div class="sr-notice {tone}">{_esc(notice)}</div></div>'
    if recall_ans is None:
        return (
            '<div class="sr-result-wrap">'
            '  <div class="sr-empty-state">Click <strong>Ask</strong> to compare the Base AI vs Simeron Recall side by side.</div>'
            '</div>'
        )
    rec_txt = recall_ans.strip() or "(no answer)"
    base_txt = (base_ans or "I don't know.").strip()
    meta_parts = []
    if latency_ms is not None:
        meta_parts.append(f'<span>Time: <strong>{_esc(_fmt_time(latency_ms))}</strong></span>')
    if footprint_mb is not None:
        fp_str = f"{footprint_mb * 1024.0:.1f} KB" if footprint_mb < 0.1 else f"{footprint_mb:.1f} MB"
        meta_parts.append(f'<span>Memory: <strong>{fp_str}</strong></span>')
    if doc_count_label:
        meta_parts.append(f'<span>Docs: <strong>{_esc(doc_count_label)}</strong></span>')
    meta_html = f'<div class="sr-answer-meta">{"".join(meta_parts)}</div>' if meta_parts else ""
    return f"""
<div class="sr-result-wrap">
  <div class="sr-compare-grid">
    <div class="sr-cmp-card sr-cmp-base">
      <div class="sr-cmp-lbl">Without Simeron Recall</div>
      <div class="sr-cmp-ans sr-cmp-muted">{_esc(base_txt)}</div>
    </div>
    <div class="sr-cmp-card sr-cmp-recall">
      <div class="sr-cmp-lbl sr-cmp-lbl-blue">With Simeron Recall</div>
      <div class="sr-cmp-ans">{_esc(rec_txt)}</div>
    </div>
  </div>
  {meta_html}
</div>
"""


def _render_status_pill(msg: str, tone: str = "emerald") -> str:
    if not msg:
        return ""
    return f'<div class="sr-toast sr-toast-{tone}">{_esc(msg)}</div>'


def _render_audit_html(
    fmt_lbl: str,
    size_mb: float,
    probe: str,
    found: bool,
    is_enc: bool,
) -> str:
    match_cls = "sr-tag-rose" if found else "sr-tag-emerald"
    match_txt = "1 match found" if found else "0 plain-text matches"
    fmt_cls = "sr-tag-emerald" if is_enc else "sr-tag-blue"
    size_str = f"{size_mb * 1024.0:.1f} KB" if size_mb < 0.1 else f"{size_mb:.1f} MB"
    plain_status = "None detected" if not found else "Header/metadata match (add password to encrypt headers)"
    return f"""
<div class="sr-audit-card">
  <div class="sr-audit-head">
    <span class="sr-tag {match_cls}">{_esc(match_txt)}</span>
    <span class="sr-tag {fmt_cls}">{_esc(fmt_lbl)}</span>
  </div>
  <div class="sr-audit-line">Searched raw memory file bytes for <code>{_esc(probe)}</code>.</div>
  <div class="sr-answer-meta">
    <span>File size: <strong>{_esc(size_str)}</strong></span>
    <span>Plain text match: <strong>{_esc(plain_status)}</strong></span>
  </div>
</div>
"""


# ---------------------------------------------------------------------------
# Core Callbacks
# ---------------------------------------------------------------------------
def ask_memory(
    question: Any,
    use_self_rerank: Any = True,
    rerank_mode: Any = "pointwise",
    top_k: Any = 2,
    min_year: Any = 0,
    preset_name: Any = PRESET_SANDBOX,
    op_log: Any = None,
) -> tuple[str, str]:
    q_clean = _safe_str(question, MAX_QUESTION_CHARS).strip()
    if not q_clean:
        return "", _render_compare_html(notice="Type a question first.", is_error=False)
    k_val = max(1, min(5, _safe_int(top_k, default=2)))
    yr_val = _safe_int(min_year, default=0)
    if yr_val < 0 or yr_val > 9999:
        return "", _render_compare_html(notice="Year must be between 0 and 9999.", is_error=True)
    rr_m = rerank_mode if rerank_mode in ("pointwise", "listwise") else "pointwise"

    mem = _build_session_memory(preset_name, op_log)
    where = {"year": {">=": yr_val}} if (yr_val > 0 and "year" in mem.metadata.columns) else None

    base_ans = _ask_base_llm_alone(mem, q_clean)
    resp = mem.ask(
        q_clean,
        top_k=k_val,
        self_rerank=bool(use_self_rerank),
        rerank_candidates=max(k_val + 2, 6),
        rerank_mode=rr_m,
        where=where,
    )
    card_html = _render_compare_html(
        resp.answer,
        base_ans,
        latency_ms=resp.latency_ms,
        footprint_mb=mem.memory_footprint_mb(),
    )
    return resp.answer, card_html


def _build_cpu_store(preset_name: Any = PRESET_SANDBOX, op_log: Any = None) -> RecallStore:
    """Build or replay session edits strictly on CPU via standalone RecallStore (zero GPU quota or LLM copy)."""
    pname = preset_name if isinstance(preset_name, str) and preset_name in PRESETS else PRESET_SANDBOX
    kind, emb_id, srm_file = PRESETS[pname]
    embedder = _get_cpu_embedder(emb_id)
    if kind == "srm" and srm_file is not None:
        local_srm = _resolve_srm_path(srm_file)
        store = RecallStore.load(local_srm, embedder=embedder, device="cpu", strict_embedder_check=False)
    else:
        store = RecallStore(
            embedder=embedder,
            key_dim=embedder.dim,
            mode="documents",
            secret_key="simeron-space-demo-vault-key",
            device="cpu",
        )
        store.add([txt for _, txt, _ in STARTER_STATUTES], metadata=[m for _, _, m in STARTER_STATUTES])
    for op in _normalize_op_log(op_log):
        act = op.get("op")
        if act == "add":
            store.add([op["text"]], metadata=[op["meta"]] if op.get("meta") else None)
        elif act == "update":
            store.update(int(op["id"]), op["text"], metadata=op.get("meta"))
        elif act == "delete":
            store.delete(int(op["id"]))
    return store


def add_custom_doc(
    doc_text: Any,
    doc_year: Any = 2026,
    preset_name: Any = PRESET_SANDBOX,
    op_log: Any = None,
) -> tuple[str, list[dict[str, Any]], str, str]:
    safe_log = _normalize_op_log(op_log)
    txt = _safe_str(doc_text, MAX_TEXT_CHARS).strip()
    if not txt:
        return _render_status_pill("Type a fact first.", "amber"), safe_log, _render_memory_list_html(safe_log), ""
    if len(safe_log) >= MAX_OPS:
        return _render_status_pill(f"Session limit reached ({MAX_OPS} edits).", "amber"), safe_log, _render_memory_list_html(safe_log), txt
    yr_val = _safe_int(doc_year, default=2026)

    store = _build_cpu_store(preset_name, safe_log)
    t0 = time.perf_counter()
    meta = {"year": yr_val} if yr_val > 0 else None
    try:
        rid = store.add([txt], metadata=[meta] if meta else None)[0]
    except Exception as exc:
        return _render_status_pill(f"Could not save: {exc}", "rose"), safe_log, _render_memory_list_html(safe_log), txt
    ms = (time.perf_counter() - t0) * 1000.0
    new_log = safe_log + [{"op": "add", "text": txt, "meta": meta}]
    return (
        _render_status_pill(f"Saved as #{rid} in {_fmt_time(ms)}. Ask about it on the right.", "emerald"),
        new_log,
        _render_memory_list_html(new_log),
        "",
    )


def amend_statute(
    record_id: Any,
    new_text: Any,
    new_year: Any = 2026,
    preset_name: Any = PRESET_SANDBOX,
    op_log: Any = None,
) -> tuple[str, list[dict[str, Any]], str]:
    safe_log = _normalize_op_log(op_log)
    txt = _safe_str(new_text, MAX_TEXT_CHARS).strip()
    if not txt:
        return _render_status_pill("Type the updated fact first.", "amber"), safe_log, _render_memory_list_html(safe_log)
    if len(safe_log) >= MAX_OPS:
        return _render_status_pill(f"Session limit reached ({MAX_OPS} edits).", "amber"), safe_log, _render_memory_list_html(safe_log)
    rid = _safe_int(record_id, default=-1)
    if rid < 0:
        return _render_status_pill("Doc # must be 0 or higher.", "rose"), safe_log, _render_memory_list_html(safe_log)
    yr_val = _safe_int(new_year, default=2026)

    store = _build_cpu_store(preset_name, safe_log)
    meta = {"year": yr_val} if yr_val > 0 else None
    t0 = time.perf_counter()
    try:
        store.update(rid, txt, metadata=meta)
    except Exception as exc:
        return _render_status_pill(f"Could not update: {exc}", "rose"), safe_log, _render_memory_list_html(safe_log)
    ms = (time.perf_counter() - t0) * 1000.0
    new_log = safe_log + [{"op": "update", "id": rid, "text": txt, "meta": meta}]
    return (
        _render_status_pill(f"Updated #{rid} in {_fmt_time(ms)}. Old text overwritten.", "blue"),
        new_log,
        _render_memory_list_html(new_log),
    )


def erase_record(
    record_id: Any,
    preset_name: Any = PRESET_SANDBOX,
    op_log: Any = None,
) -> tuple[str, list[dict[str, Any]], str]:
    safe_log = _normalize_op_log(op_log)
    if len(safe_log) >= MAX_OPS:
        return _render_status_pill(f"Session limit reached ({MAX_OPS} edits).", "amber"), safe_log, _render_memory_list_html(safe_log)
    rid = _safe_int(record_id, default=-1)
    if rid < 0:
        return _render_status_pill("Doc # must be 0 or higher.", "rose"), safe_log, _render_memory_list_html(safe_log)

    store = _build_cpu_store(preset_name, safe_log)
    t0 = time.perf_counter()
    try:
        store.delete(rid)
    except Exception as exc:
        return _render_status_pill(f"Could not delete: {exc}", "rose"), safe_log, _render_memory_list_html(safe_log)
    ms = (time.perf_counter() - t0) * 1000.0
    new_log = safe_log + [{"op": "delete", "id": rid}]
    return (
        _render_status_pill(f"Deleted #{rid} in {_fmt_time(ms)}. Permanently forgotten.", "emerald"),
        new_log,
        _render_memory_list_html(new_log),
    )


@gpu_decorator(duration=45)
def run_wiki_50k_needle_test(secret_fact: Any, question: Any) -> tuple[str, str]:
    """Load all 50,000 Wikipedia articles (24.6 MiB zstd), inject the user's secret fact (#50,000), and test recall!"""
    fact = _safe_str(secret_fact, MAX_TEXT_CHARS).strip()
    q = _safe_str(question, MAX_QUESTION_CHARS).strip()
    if not fact or not q:
        return "", _render_compare_html(notice="Enter both a secret fact and a question.", is_error=False)

    mem = _build_session_memory(PRESET_WIKI, [])
    mem.add([fact])
    base_ans = _ask_base_llm_alone(mem, q)
    resp = mem.ask(q, top_k=3, self_rerank=True, rerank_candidates=8, rerank_mode="pointwise")
    card_html = _render_compare_html(
        resp.answer,
        base_ans,
        latency_ms=resp.latency_ms,
        footprint_mb=mem.memory_footprint_mb(),
        doc_count_label="50,001",
    )
    return resp.answer, card_html


def _get_cpu_embedder(embedder_id: str) -> Any:
    """Load or reuse ONLY the CPU embedder without touching or moving the shared GPU LLM."""
    with _MODEL_LOCK:
        if embedder_id not in _MODEL_CACHE["embedders"]:
            _MODEL_CACHE["embedders"][embedder_id] = _FrozenBGEEmbedder(embedder_id, device="cpu")
        return _move_embedder_to(_MODEL_CACHE["embedders"][embedder_id], "cpu")


def inspect_srm_v2(
    probe_phrase: Any,
    passphrase: Any,
    preset_name: Any = PRESET_SANDBOX,
    op_log: Any = None,
) -> str:
    """In-memory .srm v2 serialization & plain-text scan strictly on CPU via standalone RecallStore (zero LLM touched!)."""
    store = _build_cpu_store(preset_name, op_log)
    pw = passphrase if (isinstance(passphrase, str) and len(passphrase) > 0) else None
    raw = store.save_bytes(passphrase=pw)
    size_mb = len(raw) / 1048576.0
    probe = _safe_str(probe_phrase, MAX_PROBE_CHARS).strip() or "AMBER-739"
    found = probe.encode("utf-8") in raw
    is_enc = raw.startswith(b"SRM2ENC\x00")
    vault_enc = bool(store.vault is not None and store.vault.encrypted)
    if is_enc:
        fmt_lbl = "Encrypted (AES-256-GCM whole-file)"
    elif vault_enc:
        fmt_lbl = "Bucket-Encrypted (AES-256-GCM keyed)"
    else:
        fmt_lbl = "Unencrypted Zstd (Tier 1)"
    return _render_audit_html(
        fmt_lbl=fmt_lbl,
        size_mb=size_mb,
        probe=probe,
        found=found,
        is_enc=is_enc,
    )


# ---------------------------------------------------------------------------
# Zero-Glitch Minimal Stylesheet (Dark + Light Adaptive)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --sr-bg: #f8fafc;
  --sr-card: #ffffff;
  --sr-card-2: #f1f5f9;
  --sr-border: #e2e8f0;
  --sr-border-strong: #cbd5e1;
  --sr-text: #0f172a;
  --sr-muted: #64748b;
  --sr-accent: #2563eb;
  --sr-accent-soft: rgba(37, 99, 235, 0.09);
  --sr-emerald: #059669;
  --sr-emerald-soft: rgba(16, 185, 129, 0.12);
  --sr-amber: #d97706;
  --sr-amber-soft: rgba(245, 158, 11, 0.12);
  --sr-rose: #e11d48;
  --sr-rose-soft: rgba(244, 63, 94, 0.12);
}

.dark, body.dark {
  --sr-bg: #090d16;
  --sr-card: #111827;
  --sr-card-2: #0c1220;
  --sr-border: rgba(148, 163, 184, 0.16);
  --sr-border-strong: rgba(148, 163, 184, 0.28);
  --sr-text: #f1f5f9;
  --sr-muted: #94a3b8;
  --sr-accent: #3b82f6;
  --sr-accent-soft: rgba(59, 130, 246, 0.14);
  --sr-emerald: #34d399;
  --sr-emerald-soft: rgba(16, 185, 129, 0.14);
  --sr-amber: #fbbf24;
  --sr-amber-soft: rgba(245, 158, 11, 0.14);
  --sr-rose: #fb7185;
  --sr-rose-soft: rgba(244, 63, 94, 0.14);
}

body, .gradio-container {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
  background: var(--sr-bg) !important;
  color: var(--sr-text) !important;
}

.gradio-container {
  max-width: 1040px !important;
  margin: 0 auto !important;
  padding: 16px 20px 36px !important;
}

/* Eliminate ALL double/triple Gradio block borders inside cards */
.sr-surface {
  background: var(--sr-card) !important;
  border: 1px solid var(--sr-border) !important;
  border-radius: 14px !important;
  padding: 18px !important;
  gap: 10px !important;
}

.sr-surface .block,
.sr-surface .form,
.sr-surface .wrap {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}

.gradio-container span[data-testid="block-info"],
.gradio-container label[data-testid="block-label"] {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 0 5px 0 !important;
  margin: 0 !important;
  font-size: 12px !important;
  font-weight: 600 !important;
  color: var(--sr-muted) !important;
}

.gradio-container textarea,
.gradio-container input[type="text"],
.gradio-container input[type="password"],
.gradio-container input[type="number"] {
  background: var(--sr-card-2) !important;
  border: 1px solid var(--sr-border) !important;
  border-radius: 10px !important;
  color: var(--sr-text) !important;
  font-size: 14px !important;
  padding: 10px 12px !important;
}

.gradio-container textarea:focus,
.gradio-container input:focus {
  border-color: var(--sr-accent) !important;
  box-shadow: 0 0 0 3px var(--sr-accent-soft) !important;
  outline: none !important;
}

/* Compact Hero, exact edge-to-edge alignment with tabs and cards */
.sr-hero-block,
.sr-hero-block > .prose,
.sr-hero-block .html-container {
  padding: 0 !important;
  margin: 0 !important;
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  width: 100% !important;
  overflow: visible !important;
}

.sr-hero {
  background: radial-gradient(120% 160% at 0% 0%, rgba(37, 99, 235, 0.14) 0%, transparent 55%),
              var(--sr-card);
  border: 1px solid var(--sr-border);
  border-radius: 14px;
  padding: 14px 18px;
  margin: 0 0 12px 0;
  width: 100%;
  box-sizing: border-box;
}

.sr-brand { display: flex; align-items: center; gap: 12px; }

.sr-logo {
  width: 42px;
  height: 42px;
  border-radius: 11px;
  background: #4d6ef5;
  border: 1px solid rgba(255, 255, 255, 0.16);
  box-shadow: 0 2px 10px rgba(77, 110, 245, 0.32);
  display: flex;
  align-items: center;
  justify-content: center;
  color: #ffffff;
  flex-shrink: 0;
}

.sr-title { font-size: 20px; font-weight: 700; letter-spacing: -0.02em; color: var(--sr-text); }
.sr-subtitle { margin: 2px 0 0; font-size: 13.5px; color: var(--sr-muted); }

/* Clean Segmented Tabs, ZERO melted bottom lip or stray underline! */
.gradio-container [role="tablist"],
.gradio-container .tabs > .tab-nav,
.gradio-container .tab-wrapper > [role="tablist"] {
  background: var(--sr-card) !important;
  border: 1px solid var(--sr-border) !important;
  border-radius: 12px !important;
  padding: 4px !important;
  gap: 4px !important;
  margin: 0 0 14px 0 !important;
  box-sizing: border-box !important;
  overflow: hidden !important;
}

.gradio-container [role="tablist"]::before,
.gradio-container [role="tablist"]::after,
.gradio-container .tabs > .tab-nav::before,
.gradio-container .tabs > .tab-nav::after {
  display: none !important;
  content: none !important;
}

.gradio-container [role="tablist"] > button,
.gradio-container .tabs > .tab-nav > button,
.gradio-container button[role="tab"] {
  border: none !important;
  border-bottom: 0 solid transparent !important;
  box-shadow: none !important;
  border-radius: 8px !important;
  padding: 8px 16px !important;
  font-size: 13.5px !important;
  font-weight: 500 !important;
  color: var(--sr-muted) !important;
  background: transparent !important;
  position: relative !important;
  overflow: hidden !important;
}

.gradio-container [role="tablist"] > button::before,
.gradio-container [role="tablist"] > button::after,
.gradio-container .tabs > .tab-nav > button::before,
.gradio-container .tabs > .tab-nav > button::after,
.gradio-container button[role="tab"]::before,
.gradio-container button[role="tab"]::after {
  display: none !important;
  content: none !important;
  height: 0 !important;
  border: none !important;
  background: transparent !important;
}

.gradio-container [role="tablist"] > button[aria-selected="true"],
.gradio-container .tabs > .tab-nav > button.selected,
.gradio-container button[role="tab"][aria-selected="true"] {
  background: var(--sr-accent) !important;
  color: #ffffff !important;
  font-weight: 600 !important;
  border: none !important;
  border-bottom: 0 solid transparent !important;
  box-shadow: none !important;
}

.gradio-container .tabitem {
  padding: 0 !important;
  border: none !important;
  background: transparent !important;
}

/* Primary, Danger & Non-Wrapping Sample Chips */
.sr-primary-btn {
  background: linear-gradient(180deg, #3b82f6 0%, #2563eb 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  color: #ffffff !important;
  font-weight: 600 !important;
  font-size: 14px !important;
  border-radius: 10px !important;
  padding: 10px 16px !important;
  box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25) !important;
}

.sr-secondary-btn {
  background: var(--sr-card-2) !important;
  border: 1px solid var(--sr-border-strong) !important;
  color: var(--sr-text) !important;
  font-weight: 600 !important;
  font-size: 13.5px !important;
  border-radius: 10px !important;
  padding: 9px 14px !important;
}

.sr-danger-btn {
  background: linear-gradient(180deg, #f43f5e 0%, #e11d48 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  color: #ffffff !important;
  font-weight: 600 !important;
  font-size: 13.5px !important;
  border-radius: 10px !important;
}

.sr-chip-row {
  display: grid !important;
  grid-template-columns: 1fr 1fr !important;
  gap: 8px !important;
}

.sr-chip-row > button {
  min-width: 0 !important;
  width: 100% !important;
  background: var(--sr-card-2) !important;
  border: 1px solid var(--sr-border) !important;
  color: var(--sr-muted) !important;
  border-radius: 999px !important;
  font-size: 12.5px !important;
  font-weight: 500 !important;
  padding: 6px 12px !important;
}

.sr-chip-row > button:hover {
  border-color: var(--sr-accent) !important;
  color: var(--sr-text) !important;
}

/* Section Headers */
.sr-sec-title { font-size: 15px; font-weight: 600; color: var(--sr-text); margin: 0 0 2px; }
.sr-sec-sub { font-size: 13px; color: var(--sr-muted); margin: 0 0 6px; line-height: 1.45; }

/* Memory List (full readable text, ZERO clipped ellipsis) */
.sr-list-wrap { margin-top: 4px; }

.sr-list-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  font-weight: 600;
  color: var(--sr-muted);
  margin-bottom: 8px;
}

.sr-muted-sm { font-size: 12px; color: var(--sr-muted); font-weight: 500; }
.sr-rows { display: flex; flex-direction: column; gap: 7px; }

.sr-row {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  background: var(--sr-card-2);
  border: 1px solid var(--sr-border);
  border-radius: 10px;
  padding: 9px 11px;
}

.sr-row-updated { border-color: rgba(59, 130, 246, 0.45); background: var(--sr-accent-soft); }
.sr-row-added { border-color: rgba(16, 185, 129, 0.45); background: var(--sr-emerald-soft); }
.sr-row-deleted { opacity: 0.48; text-decoration: line-through; }

.sr-id {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 600;
  padding: 2px 6px;
  border-radius: 5px;
  background: var(--sr-card);
  border: 1px solid var(--sr-border);
  color: var(--sr-muted);
  flex-shrink: 0;
  margin-top: 1px;
}

.sr-row-txt { font-size: 13px; line-height: 1.4; color: var(--sr-text); flex: 1; white-space: normal; word-break: break-word; }

.sr-tag {
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  flex-shrink: 0;
}

.sr-tag-blue { background: var(--sr-accent-soft); color: var(--sr-accent); }
.sr-tag-emerald { background: var(--sr-emerald-soft); color: var(--sr-emerald); }
.sr-tag-amber { background: var(--sr-amber-soft); color: var(--sr-amber); }
.sr-tag-rose { background: var(--sr-rose-soft); color: var(--sr-rose); }

/* Side-by-Side Comparison Card */
.sr-result-wrap { margin-top: 4px; }

.sr-empty-state {
  border: 1px dashed var(--sr-border-strong);
  border-radius: 12px;
  padding: 26px 18px;
  text-align: center;
  font-size: 13.5px;
  color: var(--sr-muted);
  background: var(--sr-card-2);
}

.sr-compare-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}

.sr-cmp-card {
  border-radius: 12px;
  padding: 14px 16px;
  border: 1px solid var(--sr-border);
  background: var(--sr-card-2);
}

.sr-cmp-recall {
  background: linear-gradient(180deg, var(--sr-accent-soft) 0%, var(--sr-card-2) 100%);
  border-color: rgba(59, 130, 246, 0.42);
}

.sr-cmp-lbl {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--sr-muted);
  margin-bottom: 6px;
}

.sr-cmp-lbl-blue { color: var(--sr-accent); }
.sr-cmp-ans { font-size: 17px; font-weight: 600; line-height: 1.4; color: var(--sr-text); word-break: break-word; }
.sr-cmp-muted { font-size: 14px; font-weight: 400; color: var(--sr-muted); }

.sr-answer-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  margin-top: 10px;
  padding: 10px 14px;
  border-radius: 10px;
  border: 1px solid var(--sr-border);
  background: var(--sr-card-2);
  font-size: 12.5px;
  color: var(--sr-muted);
}

.sr-answer-meta strong { color: var(--sr-text); font-weight: 600; }

/* Inline Status Toast & Audit Card */
.sr-toast { padding: 9px 12px; border-radius: 9px; font-size: 12.5px; font-weight: 500; }
.sr-toast-emerald { background: var(--sr-emerald-soft); color: var(--sr-emerald); }
.sr-toast-blue { background: var(--sr-accent-soft); color: var(--sr-accent); }
.sr-toast-amber { background: var(--sr-amber-soft); color: var(--sr-amber); }
.sr-toast-rose { background: var(--sr-rose-soft); color: var(--sr-rose); }

.sr-audit-card { background: var(--sr-card-2); border: 1px solid var(--sr-border); border-radius: 12px; padding: 16px; }
.sr-audit-head { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
.sr-audit-line { font-size: 13px; color: var(--sr-muted); }
.sr-audit-line code { font-family: 'JetBrains Mono', monospace; color: var(--sr-text); }

.sr-notice { padding: 12px 14px; border-radius: 10px; font-size: 13px; font-weight: 500; }
.sr-notice-info { background: var(--sr-accent-soft); color: var(--sr-accent); }
.sr-notice-err { background: var(--sr-rose-soft); color: var(--sr-rose); }

.sr-accordion {
  margin-top: 8px !important;
  border: 1px solid var(--sr-border) !important;
  border-radius: 10px !important;
  background: var(--sr-card-2) !important;
  padding: 10px 12px !important;
  overflow: hidden !important;
}

.sr-accordion,
.sr-accordion > *,
.sr-accordion .label-wrap,
.sr-accordion button {
  overflow: hidden !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
}

.sr-accordion::-webkit-scrollbar,
.sr-accordion *::-webkit-scrollbar {
  display: none !important;
  width: 0 !important;
  height: 0 !important;
}

@media (max-width: 780px) {
  .sr-compare-grid { grid-template-columns: 1fr !important; }
}
"""


def _build_theme() -> gr.Theme:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )


def _launch_supports(param: str) -> bool:
    try:
        return param in inspect.signature(gr.Blocks.launch).parameters
    except Exception:
        return False


def ui_add_doc(doc_text: Any, op_log: Any = None) -> tuple[str, list[dict[str, Any]], str, str]:
    return add_custom_doc(doc_text, 2026, PRESET_SANDBOX, op_log)


def ui_amend_doc(record_id: Any, new_text: Any, op_log: Any = None) -> tuple[str, list[dict[str, Any]], str]:
    return amend_statute(record_id, new_text, 2026, PRESET_SANDBOX, op_log)


def ui_delete_doc(record_id: Any, op_log: Any = None) -> tuple[str, list[dict[str, Any]], str]:
    return erase_record(record_id, PRESET_SANDBOX, op_log)


@gpu_decorator(duration=60)
def ui_ask_memory(question: Any, op_log: Any = None) -> tuple[str, str]:
    return ask_memory(question, True, "pointwise", 2, 0, PRESET_SANDBOX, op_log)


def ui_inspect_file(probe_phrase: Any, passphrase: Any, op_log: Any = None) -> str:
    return inspect_srm_v2(probe_phrase, passphrase, PRESET_SANDBOX, op_log)


def build_demo() -> gr.Blocks:
    blocks_kwargs: dict[str, Any] = {"title": "Simeron Recall"}
    if not _launch_supports("theme"):
        blocks_kwargs["theme"] = _build_theme()
    if not _launch_supports("css"):
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        op_log_state = gr.State([])
        plain_ans_state = gr.State("")
        wiki_ans_state = gr.State("")

        gr.HTML(_render_hero_html(), elem_classes=["sr-hero-block"])

        with gr.Tabs():
            # ---------------------------------------------------------------
            # Tab 1: Try It Live (Teach + Ask + Side-by-Side Proof + Edit/Delete)
            # ---------------------------------------------------------------
            with gr.Tab("Try It Live"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=6, elem_classes=["sr-surface"]):
                        gr.HTML(
                            '<div class="sr-sec-title">1. Teach the AI anything</div>'
                            '<p class="sr-sec-sub">Add any new fact, code, or rule the AI has never seen before.</p>'
                        )
                        add_txt = gr.Textbox(
                            container=False,
                            lines=2,
                            placeholder="e.g. My dog's name is Rocket and his favorite treat is peanut butter.",
                        )
                        add_btn = gr.Button("Save to Memory", variant="secondary", elem_classes=["sr-secondary-btn"])
                        mem_toast = gr.HTML("")
                        ledger_html = gr.HTML(_render_memory_list_html([]))

                        with gr.Accordion("Edit or Delete a fact", open=False, elem_classes=["sr-accordion"]):
                            with gr.Row():
                                am_id = gr.Number(value=0, precision=0, label="Doc #", container=True)
                                del_btn = gr.Button("Delete Doc #", variant="stop", elem_classes=["sr-danger-btn"])
                            am_txt = gr.Textbox(
                                container=False,
                                lines=2,
                                value="Internal Note: The secret launch code for Project Orion is now SILVER-902.",
                                placeholder="New text to replace that doc...",
                            )
                            am_btn = gr.Button("Update Doc #", variant="secondary", elem_classes=["sr-secondary-btn"])

                    with gr.Column(scale=6, elem_classes=["sr-surface"]):
                        gr.HTML(
                            '<div class="sr-sec-title">2. Ask &amp; Compare</div>'
                            '<p class="sr-sec-sub">See what the base AI answers alone vs with Simeron Recall.</p>'
                        )
                        q_in = gr.Textbox(
                            container=False,
                            lines=2,
                            value="What is the launch code for Project Orion?",
                            placeholder="Ask about any fact on the left...",
                        )
                        with gr.Row(elem_classes=["sr-chip-row"]):
                            chip_0 = gr.Button("Project Orion code", size="sm")
                            chip_1 = gr.Button("Acme refund limit", size="sm")
                        ask_btn = gr.Button("Ask", variant="primary", elem_classes=["sr-primary-btn"])
                        ans_card = gr.HTML(_render_compare_html())

                chip_0.click(lambda: "What is the launch code for Project Orion?", outputs=[q_in])
                chip_1.click(lambda: "What is the refund limit for Acme Pro?", outputs=[q_in])

                add_btn.click(
                    ui_add_doc,
                    inputs=[add_txt, op_log_state],
                    outputs=[mem_toast, op_log_state, ledger_html, add_txt],
                )
                am_btn.click(
                    ui_amend_doc,
                    inputs=[am_id, am_txt, op_log_state],
                    outputs=[mem_toast, op_log_state, ledger_html],
                )
                del_btn.click(
                    ui_delete_doc,
                    inputs=[am_id, op_log_state],
                    outputs=[mem_toast, op_log_state, ledger_html],
                )
                ask_btn.click(
                    ui_ask_memory,
                    inputs=[q_in, op_log_state],
                    outputs=[plain_ans_state, ans_card],
                )

            # ---------------------------------------------------------------
            # Tab 2: 50,000-Doc Scale Test (Hide Your Secret in 50K Wikipedia!)
            # ---------------------------------------------------------------
            with gr.Tab("50,000-Doc Scale Test"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=6, elem_classes=["sr-surface"]):
                        gr.HTML(
                            '<div class="sr-sec-title">Hide a secret inside 50,000 Wikipedia articles</div>'
                            '<p class="sr-sec-sub">All 50,000 articles fit in 24.6 MiB. Add your own secret fact below and test if Simeron Recall finds it.</p>'
                        )
                        gr.HTML('<div class="sr-list-hdr"><span>Your secret fact</span></div>')
                        w_secret = gr.Textbox(
                            container=False,
                            lines=2,
                            value="The secret vault code for Helios Lab is COBALT-8492.",
                        )
                        gr.HTML('<div class="sr-list-hdr" style="margin-top:6px"><span>Your question</span></div>')
                        w_q = gr.Textbox(
                            container=False,
                            lines=2,
                            value="What is the secret vault code for Helios Lab?",
                        )
                        w_btn = gr.Button("Add to 50,000 Docs & Ask", variant="primary", elem_classes=["sr-primary-btn"])
                    with gr.Column(scale=6, elem_classes=["sr-surface"]):
                        gr.HTML(
                            '<div class="sr-sec-title">Result across 50,001 docs</div>'
                            '<p class="sr-sec-sub">Base AI has never seen your secret. Simeron Recall pulls it out of 24.6 MiB.</p>'
                        )
                        w_out = gr.HTML(_render_compare_html())
                w_btn.click(run_wiki_50k_needle_test, inputs=[w_secret, w_q], outputs=[wiki_ans_state, w_out])

            # ---------------------------------------------------------------
            # Tab 3: Privacy Check (Zero Plain-Text Scan on CPU)
            # ---------------------------------------------------------------
            with gr.Tab("Privacy Check"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=6, elem_classes=["sr-surface"]):
                        gr.HTML(
                            '<div class="sr-sec-title">Check the saved memory file</div>'
                            '<p class="sr-sec-sub">Verify that none of your facts are stored in plain text.</p>'
                        )
                        gr.HTML('<div class="sr-list-hdr"><span>Word to search for</span></div>')
                        pr_in = gr.Textbox(container=False, value="AMBER-739")
                        gr.HTML('<div class="sr-list-hdr" style="margin-top:6px"><span>Password (optional)</span></div>')
                        pw_in = gr.Textbox(
                            container=False,
                            placeholder="Leave blank or encrypt with a password",
                            type="password",
                        )
                        pr_btn = gr.Button("Check File", variant="primary", elem_classes=["sr-primary-btn"])
                    with gr.Column(scale=6, elem_classes=["sr-surface"]):
                        gr.HTML(
                            '<div class="sr-sec-title">File scan result</div>'
                            '<p class="sr-sec-sub">Scans the raw bytes of the saved memory file in RAM.</p>'
                        )
                        pr_out = gr.HTML(
                            '<div class="sr-empty-state">Click <strong>Check File</strong> to scan for plain text.</div>'
                        )
                pr_btn.click(
                    ui_inspect_file,
                    inputs=[pr_in, pw_in, op_log_state],
                    outputs=[pr_out],
                )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    launch_kwargs: dict[str, Any] = {"show_error": True}
    if _launch_supports("theme"):
        launch_kwargs["theme"] = _build_theme()
    if _launch_supports("css"):
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)
