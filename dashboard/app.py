"""Titania Technologies — zkFL Audit Dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Titania Technologies",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  /* Hide default Streamlit chrome */
  #MainMenu, footer, header { visibility: hidden; }

  /* Page background */
  .stApp { background: #0f1117; color: #e8eaf0; }

  /* Hero banner */
  .hero {
    background: linear-gradient(135deg, #1a1f2e 0%, #0d1b3e 60%, #0a2a4a 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 2rem 2.5rem 1.6rem;
    margin-bottom: 1.5rem;
  }
  .hero h1 { font-size: 2rem; font-weight: 700; color: #e8eaf0; margin: 0 0 0.3rem; }
  .hero .subtitle { font-size: 0.85rem; color: #6b7fa3; margin-bottom: 1rem; }
  .badge {
    display: inline-block;
    background: #0e2a47;
    border: 1px solid #1e4a7a;
    border-radius: 6px;
    padding: 0.25rem 0.75rem;
    font-size: 0.75rem;
    color: #7eb8f7;
    margin-right: 0.5rem;
  }

  /* KPI cards */
  .kpi-card {
    background: #161b2e;
    border: 1px solid #1e2d4a;
    border-radius: 10px;
    padding: 1.1rem 1.3rem;
    text-align: center;
  }
  .kpi-label { font-size: 0.72rem; color: #6b7fa3; text-transform: uppercase; letter-spacing: 0.08em; }
  .kpi-value { font-size: 2rem; font-weight: 700; color: #e8eaf0; margin: 0.2rem 0; }
  .kpi-delta { font-size: 0.78rem; }
  .kpi-delta.good { color: #34d399; }
  .kpi-delta.bad  { color: #f87171; }
  .kpi-delta.neutral { color: #6b7fa3; }

  /* Section headers */
  .section-title {
    font-size: 0.8rem;
    font-weight: 600;
    color: #6b7fa3;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin: 1.5rem 0 0.8rem;
  }

  /* Audit table */
  .audit-header {
    display: grid;
    grid-template-columns: 55px 70px 70px 70px 70px 100px 1fr 90px;
    gap: 0;
    padding: 0.4rem 1rem;
    background: #161b2e;
    border-radius: 8px 8px 0 0;
    border: 1px solid #1e2d4a;
    font-size: 0.7rem;
    font-weight: 600;
    color: #6b7fa3;
    text-transform: uppercase;
    letter-spacing: 0.07em;
  }
  .audit-row {
    display: grid;
    grid-template-columns: 55px 70px 70px 70px 70px 100px 1fr 90px;
    gap: 0;
    padding: 0.65rem 1rem;
    border-left: 1px solid #1e2d4a;
    border-right: 1px solid #1e2d4a;
    border-bottom: 1px solid #1a2540;
    font-size: 0.82rem;
    align-items: center;
    transition: background 0.15s;
  }
  .audit-row:hover { background: #161b2e; }
  .audit-row:last-child { border-radius: 0 0 8px 8px; border-bottom: 1px solid #1e2d4a; }
  .status-ok   { color: #34d399; font-weight: 600; }
  .status-fail { color: #f87171; font-weight: 600; }
  .status-na   { color: #374151; }
  .mono { font-family: 'JetBrains Mono', 'Fira Code', monospace; font-size: 0.75rem; }
  .chain-link a { color: #7eb8f7; text-decoration: none; }
  .chain-link a:hover { text-decoration: underline; }
  .loss-val { color: #a5b4fc; }
  .acc-val  { color: #34d399; }
  .mi-val   { color: #fb923c; }

  /* Expander override */
  .streamlit-expanderHeader { background: #161b2e !important; }
  details summary { font-size: 0.8rem; color: #6b7fa3; }
</style>
""", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────────────────

AUDIT_DIR = Path("artifacts/audit")
ETHERSCAN = "https://sepolia.etherscan.io/tx/0x"


@st.cache_data(ttl=30)
def load_audit() -> dict:
    meta_path = AUDIT_DIR / "round_000.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    fit_logs, eval_logs = [], []
    for f in sorted(AUDIT_DIR.glob("round_*_fit.json")):
        fit_logs.append(json.loads(f.read_text()))
    for f in sorted(AUDIT_DIR.glob("round_*_evaluate.json")):
        eval_logs.append(json.loads(f.read_text()))

    return {"meta": meta, "fit": fit_logs, "eval": eval_logs}


data = load_audit()
meta = data["meta"]
fit_logs = data["fit"]
eval_logs = data["eval"]
config = meta.get("config", {})

if not fit_logs:
    st.error("No audit logs found. Run `python3 -m server.app` first.")
    st.stop()

# ── Hero ──────────────────────────────────────────────────────────────────────

anchored_count = sum(1 for d in fit_logs + eval_logs if d.get("chain_anchor"))
zk_all_ok = all(d.get("zk_verified") for d in fit_logs)
commit_all_ok = all(d.get("commitment_match") for d in fit_logs)

st.markdown(f"""
<div class="hero">
  <h1>🏥 Titania Technologies</h1>
  <div class="subtitle">Privacy-preserving federated learning · zkFL audit dashboard</div>
  <span class="badge">🏛 {config.get('num_hospitals', '?')} hospitals</span>
  <span class="badge">🔄 {config.get('num_rounds', '?')} rounds</span>
  <span class="badge">🛡 {config.get('threat_model', '?')}</span>
  <span class="badge">{'✅ ZK proofs verified' if zk_all_ok else '❌ ZK proofs'}</span>
  <span class="badge">{'✅ Commitments matched' if commit_all_ok else '❌ Commitments'}</span>
  <span class="badge">⛓ {anchored_count} / {len(fit_logs) + len(eval_logs)} logs anchored on Sepolia</span>
</div>
""", unsafe_allow_html=True)

# ── KPIs ──────────────────────────────────────────────────────────────────────

last_eval = eval_logs[-1] if eval_logs else {}
last_fit  = fit_logs[-1]  if fit_logs  else {}
final_acc  = last_eval.get("metrics", {}).get("accuracy", 0)
final_loss = last_eval.get("metrics", {}).get("loss", 0)
final_mi   = last_eval.get("privacy_metrics", {}).get("attack_advantage", 0)
final_auroc = last_eval.get("privacy_metrics", {}).get("auroc", 0)

c1, c2, c3, c4 = st.columns(4)
for col, label, value, delta, delta_cls in [
    (c1, "Final Accuracy",  f"{final_acc:.1%}",   "↑ across 6 rounds",      "good"),
    (c2, "Final Eval Loss", f"{final_loss:.4f}", "↓ converging",            "good"),
    (c3, "MI AUROC",        f"{final_auroc:.3f}", "< 0.5 = attacker fails", "good" if final_auroc < 0.5 else "bad"),
    (c4, "ZK / Commit",     f"{'✓ / ✓' if zk_all_ok and commit_all_ok else '✗'}", "all rounds verified", "good" if zk_all_ok and commit_all_ok else "bad"),
]:
    col.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{value}</div>
      <div class="kpi-delta {delta_cls}">{delta}</div>
    </div>
    """, unsafe_allow_html=True)

# ── Charts ────────────────────────────────────────────────────────────────────

st.markdown('<div class="section-title">Training progression</div>', unsafe_allow_html=True)

rounds       = [d["round"] for d in fit_logs]
train_losses = [d["metrics"]["train_loss"] for d in fit_logs]
eval_losses  = [d["metrics"].get("loss", 0) for d in eval_logs]
accuracies   = [d["metrics"].get("accuracy", 0) for d in eval_logs]
mi_adv       = [d["privacy_metrics"]["attack_advantage"] for d in eval_logs]
aurocs       = [d["privacy_metrics"]["auroc"] for d in eval_logs]

CHART_BG   = "#0f1117"
GRID_COLOR = "#1e2d4a"
FONT_COLOR = "#6b7fa3"

def base_layout(title=""):
    return dict(
        title=dict(text=title, font=dict(color=FONT_COLOR, size=12)),
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        font=dict(color=FONT_COLOR, size=11),
        xaxis=dict(showgrid=True, gridcolor=GRID_COLOR, zeroline=False, tickfont=dict(size=10)),
        yaxis=dict(showgrid=True, gridcolor=GRID_COLOR, zeroline=False, tickfont=dict(size=10)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        margin=dict(l=40, r=20, t=36, b=36),
    )

ch1, ch2 = st.columns(2)

with ch1:
    fig = go.Figure(layout=base_layout("Loss over rounds"))
    fig.add_trace(go.Scatter(
        x=rounds, y=train_losses, name="Train loss",
        mode="lines+markers", line=dict(color="#818cf8", width=2),
        marker=dict(size=6),
    ))
    fig.add_trace(go.Scatter(
        x=rounds, y=eval_losses, name="Eval loss",
        mode="lines+markers", line=dict(color="#f472b6", width=2, dash="dot"),
        marker=dict(size=6),
    ))
    fig.update_xaxes(title_text="Round", tickvals=rounds)
    fig.update_yaxes(title_text="Loss")
    st.plotly_chart(fig, use_container_width=True)

with ch2:
    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Scatter(
        x=rounds, y=accuracies, name="Accuracy",
        mode="lines+markers", line=dict(color="#34d399", width=2),
        marker=dict(size=6),
    ), secondary_y=False)
    fig2.add_trace(go.Scatter(
        x=rounds, y=aurocs, name="MI AUROC",
        mode="lines+markers", line=dict(color="#fb923c", width=2, dash="dot"),
        marker=dict(size=6),
    ), secondary_y=True)
    fig2.update_layout(**base_layout("Accuracy & privacy over rounds"))
    fig2.update_yaxes(title_text="Accuracy", secondary_y=False,
                      showgrid=True, gridcolor=GRID_COLOR)
    fig2.update_yaxes(title_text="MI AUROC", secondary_y=True,
                      showgrid=False)
    fig2.update_xaxes(title_text="Round", tickvals=rounds)
    st.plotly_chart(fig2, use_container_width=True)

# ── Audit trail ───────────────────────────────────────────────────────────────

st.markdown('<div class="section-title">Round-by-round audit trail</div>', unsafe_allow_html=True)

st.markdown("""
<div class="audit-header">
  <div>Round</div>
  <div>Train loss</div>
  <div>Accuracy</div>
  <div>ZK proof</div>
  <div>Commit</div>
  <div>Anchored block</div>
  <div>Sepolia tx</div>
  <div>AUROC</div>
</div>
""", unsafe_allow_html=True)

eval_by_round = {d["round"]: d for d in eval_logs}

rows_html = ""
for fit in fit_logs:
    r    = fit["round"]
    evl  = eval_by_round.get(r, {})
    pm   = evl.get("privacy_metrics", {})

    train_loss = fit["metrics"].get("train_loss", 0)
    accuracy   = evl.get("metrics", {}).get("accuracy", 0)
    auroc      = pm.get("auroc", None)

    zk  = fit.get("zk_verified")
    cm  = fit.get("commitment_match")
    zk_html = '<span class="status-ok">✓ verified</span>' if zk else ('<span class="status-fail">✗ failed</span>' if zk is False else '<span class="status-na">—</span>')
    cm_html = '<span class="status-ok">✓ match</span>'   if cm else ('<span class="status-fail">✗ mismatch</span>' if cm is False else '<span class="status-na">—</span>')

    anchor = fit.get("chain_anchor")
    if anchor:
        tx   = anchor["tx_hash"]
        blk  = anchor["block"]
        block_html = f'<span class="mono">{blk}</span>'
        tx_html    = f'<div class="chain-link mono"><a href="{ETHERSCAN}{tx}" target="_blank">{tx[:14]}…</a></div>'
    else:
        block_html = '<span class="status-na">not anchored</span>'
        tx_html    = '<span class="status-na">—</span>'

    auroc_cls  = "status-ok" if auroc is not None and auroc < 0.5 else "mi-val"
    auroc_html = f'<span class="{auroc_cls}">{auroc:.3f}</span>' if auroc is not None else '<span class="status-na">—</span>'

    rows_html += f"""
    <div class="audit-row">
      <div><strong>{r}</strong></div>
      <div class="loss-val">{train_loss:.4f}</div>
      <div class="acc-val">{accuracy:.1%}</div>
      <div>{zk_html}</div>
      <div>{cm_html}</div>
      <div>{block_html}</div>
      <div>{tx_html}</div>
      <div>{auroc_html}</div>
    </div>"""

st.markdown(rows_html, unsafe_allow_html=True)

# ── TEE attestations ──────────────────────────────────────────────────────────

st.markdown('<div class="section-title">TEE attestations</div>', unsafe_allow_html=True)

for fit in fit_logs:
    tee = fit.get("tee_attestation")
    if not tee:
        continue
    r = fit["round"]
    pcrs = tee.get("pcrs", {})
    with st.expander(f"Round {r} — module {tee.get('module_id', '?')}  ·  {tee.get('timestamp', '')[:19]}"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Platform configuration registers**")
            for k, v in pcrs.items():
                label = {"0": "PCR0 · code", "1": "PCR1 · kernel", "2": "PCR2 · round data"}.get(k, f"PCR{k}")
                st.code(f"{label}\n{v}", language=None)
        with c2:
            st.markdown("**Attestation metadata**")
            st.json({
                "module_id":  tee.get("module_id"),
                "digest":     tee.get("digest"),
                "public_key": tee.get("public_key"),
                "nonce":      tee.get("nonce"),
            })
