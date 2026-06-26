"""
app_ui.py
Streamlit front end for the telecom multi-agent system. Three jobs in one file:
  1. FRONTEND   — a text box, a live node-by-node trace, the final answer.
  2. UPLOAD     — an st.file_uploader: the front door for user CSV/Excel files.
  3. ENTRYPOINT — for deployment, this replaces the test_*.py scripts. The app
                  container's command becomes `streamlit run app_ui.py`.

Intent is AUTO-DETECTED from the typed request (no Store/Analyze/Train buttons):
the supervisor reads the request and routes to ingest / sql / data / done itself.
Example requests:
  - "store this file in the database and tell me the churn rate"   (ingest -> sql)
  - "analyze this dataset and show key charts"                     (data, analysis)
  - "train a model to predict churn on this file"                  (data, modeling)
  - "what is the average monthly charge per city?"                 (sql, no upload)

Run locally:   docker compose exec app streamlit run app_ui.py --server.address 0.0.0.0
(then publish port 8501 on the app service, or run on the host with the DBs up).
"""
import os
import streamlit as st
from graph.supervisor import build_graph

UPLOAD_DIR = "uploads"

st.set_page_config(page_title="Telecom Data Agent", page_icon="📊", layout="wide")
st.title("Telecom Multi-Agent Data Assistant")
st.caption("Ask a question, or upload a CSV to store, analyze, or train on. "
           "The supervisor figures out what to do from your request.")


@st.cache_resource
def get_graph():
    """Compile the graph once and reuse it across reruns (it has no per-run state)."""
    return build_graph()


def _save_upload(uploaded) -> tuple[str, str]:
    """Persist the uploaded file to disk so the kernel/ingest tool can read it by path.
    Returns (absolute_path, file_type)."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    path = os.path.join(UPLOAD_DIR, uploaded.name)
    with open(path, "wb") as f:
        f.write(uploaded.getbuffer())
    ftype = "excel" if uploaded.name.lower().endswith((".xlsx", ".xls")) else "csv"
    return os.path.abspath(path), ftype


def _render_update(node_name: str, update: dict):
    """Render one node's contribution to the trace as it streams in."""
    st.markdown(f"**`[{node_name}]`**")
    if not isinstance(update, dict):
        return
    if update.get("route"):
        st.caption(f"routed → **{update['route']}** — {update.get('reason', '')}")
    if "qa_ok" in update:
        st.caption("✅ QA passed" if update["qa_ok"]
                   else f"⚠️ QA flagged: {update.get('qa_feedback', '')}")
    if update.get("ingest_result"):
        ir = update["ingest_result"]
        tables = ir.get("tables") or []
        if len(tables) > 1:
            # multi-sheet Excel ingest: one line per sheet, success or failure
            for t in tables:
                if t.get("error"):
                    st.caption(f"❌ sheet '{t.get('sheet', '?')}': {t['error']}")
                else:
                    note = f" — _{t['advisor_note']}_" if t.get("advisor_note") else ""
                    st.caption(f"🗄️ sheet **{t.get('sheet', '?')}** → table "
                               f"**{t['table']}** ({t['rows']} rows){note}")
        elif ir.get("error"):
            st.caption(f"❌ ingest error: {ir['error']}")
        else:
            note = f" — _{ir['advisor_note']}_" if ir.get("advisor_note") else ""
            st.caption(f"🗄️ stored table **{ir['table']}** ({ir['rows']} rows){note}")
    if update.get("sql_result"):
        sr = update["sql_result"]
        if sr.get("error"):
            st.caption(f"❌ sql error: {sr['error']}")
        else:
            st.code(sr.get("sql", ""), language="sql")
    if update.get("data_result"):
        dr = update["data_result"]
        if dr.get("error"):
            st.caption(f"⚠️ data agent: {dr['error']}")
        else:
            st.caption(f"📓 data agent ran {dr.get('n_cells', 0)} cells "
                       f"({', '.join(dr.get('phases', [])) or 'n/a'})")
            if dr.get("critic"):
                cr = dr["critic"]
                st.caption(f"🔎 critic: trained={cr['trained']}, sound={cr['sound']}, {cr['metric']}")


# --- inputs ---
uploaded = st.file_uploader("Optional — upload a CSV or Excel file",
                            type=["csv", "xlsx", "xls"])

upload_path, upload_ftype, selected_sheets = None, None, None
sheets_pending = False   # True = multi-sheet Excel file uploaded, nothing picked yet

if uploaded is not None:
    upload_path, upload_ftype = _save_upload(uploaded)
    st.info(f"Uploaded **{uploaded.name}** → `{upload_path}`")
    if upload_ftype == "excel":
        from db_access.csv_ingest import list_excel_sheets
        try:
            sheets = list_excel_sheets(upload_path)
        except Exception as e:
            st.error(f"Could not read Excel file: {e}")
            sheets = []
        if len(sheets) > 1:
            # ask EVERY time — a workbook's sheets are only known once it's uploaded,
            # so this can't be decided ahead of time the way file_type can.
            selected_sheets = st.multiselect(
                f"This workbook has {len(sheets)} sheets — pick which one(s) to use",
                sheets)
            sheets_pending = len(selected_sheets) == 0
        elif sheets:
            selected_sheets = sheets   # only one sheet — nothing to ask

request = st.text_input(
    "Your request",
    placeholder="e.g. store this file in the database and tell me the churn rate")
if sheets_pending:
    st.caption("⬆️ Select at least one sheet above before running.")
run = st.button("Run", type="primary", disabled=not request.strip() or sheets_pending)

if run and request.strip():
    state = {"request": request.strip(), "steps": 0}
    if upload_path:
        state["upload_path"] = upload_path
        state["file_type"] = upload_ftype
        if selected_sheets:
            state["selected_sheets"] = selected_sheets

    graph = get_graph()
    final_answer = None
    final_state: dict = {}

    st.subheader("Run trace")
    trace = st.container()
    with st.spinner("Working through the graph…"):
        try:
            for event in graph.stream(state):
                for node_name, update in event.items():
                    if isinstance(update, dict):
                        final_state.update(update)
                        if update.get("answer"):
                            final_answer = update["answer"]
                    with trace:
                        _render_update(node_name, update)
        except Exception as e:
            st.error(f"The run failed: {e}")
            st.stop()

    # --- final answer ---
    st.subheader("Answer")
    if final_answer:
        st.success(final_answer)
    else:
        st.warning("No answer was produced.")

    # --- downloads: notebook + dataset CSV, if the data agent produced them ---
    dr = final_state.get("data_result") or {}
    nb = dr.get("notebook")
    if nb and os.path.exists(nb):
        with open(nb, "rb") as f:
            st.download_button("⬇️ Download notebook (.ipynb)", f.read(),
                               file_name=os.path.basename(nb),
                               mime="application/x-ipynb+json")
    csv_path = dr.get("csv")
    if csv_path and os.path.exists(csv_path):
        with open(csv_path, "rb") as f:
            st.download_button("⬇️ Download dataset CSV", f.read(),
                               file_name=os.path.basename(csv_path), mime="text/csv")
