import os
import re
import json
import base64
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# ---------------------------------------------------------------------------
# 1. Page Configuration & API Key Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Tower Site Field-Engineer Assistant",
    page_icon="📡",
    layout="wide",
)

load_dotenv(override=True)

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key and "GOOGLE_API_KEY" in st.secrets:
    api_key = st.secrets["GOOGLE_API_KEY"]
    os.environ["GOOGLE_API_KEY"] = api_key

if not api_key:
    st.error("GOOGLE_API_KEY not found. Add it to your .env file locally or Streamlit Secrets in the cloud.")
    st.stop()

# ---------------------------------------------------------------------------
# 2. Directory & Model Constants
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = PROJECT_DIR / "knowledge_base"
DATA_DIR = PROJECT_DIR / "data"
IMAGE_DIR = PROJECT_DIR / "images"
VECTOR_DIR = PROJECT_DIR / "vector_store"
VECTOR_DIR.mkdir(exist_ok=True)
IMAGE_ROOT = IMAGE_DIR.resolve()

CHAT_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "models/gemini-embedding-001"

SECTION_RE = re.compile(r"^((?:EM|TG|SOP)-\d{2})\s*\|\s*(.+)$", re.MULTILINE)
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b", re.I)
CODE_RE = re.compile(r"\b([AHP]-\d{2})\b", re.I)

# ---------------------------------------------------------------------------
# 3. Cached Initialization (Models, Knowledge Base, Vector Store, Data)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing Gemini models & knowledge index...")
def init_resources():
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        matches = list(SECTION_RE.finditer(text))
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            sec_id = m.group(1)
            title = m.group(2).strip()
            content = text[start:end].strip()

            full_text = f"{sec_id} | {title}\n{content}"
            for idx, part in enumerate(splitter.split_text(full_text), start=1):
                chunks.append(
                    Document(
                        page_content=part,
                        metadata={
                            "chunk_id": f"{sec_id}_CHUNK_{idx:03d}",
                            "section_id": sec_id,
                            "title": title,
                            "source_file": path.name,
                            "source_path": f"knowledge_base/{path.name}",
                            "source_type": "knowledge_base",
                            "revision": "1.0",
                        },
                    )
                )

    faiss_path = VECTOR_DIR / "knowledge_faiss"
    if faiss_path.exists():
        vectorstore = FAISS.load_local(
            str(faiss_path), embeddings, allow_dangerous_deserialization=True
        )
    else:
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(str(faiss_path))

    def tok(t):
        return re.findall(r"[a-z0-9\-]+", t.lower())

    bm25 = BM25Okapi([tok(c.page_content) for c in chunks])

    sites_df = pd.read_csv(DATA_DIR / "site_register.csv")
    incidents_df = pd.read_csv(DATA_DIR / "incident_history.csv")
    catalogue = json.loads((DATA_DIR / "artifact_catalogue.json").read_text(encoding="utf-8"))
    artifacts = {a["artifact_id"]: a for a in catalogue}

    return llm, chunks, vectorstore, bm25, sites_df, incidents_df, catalogue, artifacts


llm, chunks, vectorstore, bm25, sites_df, incidents_df, catalogue, ARTIFACTS = init_resources()

# ---------------------------------------------------------------------------
# 4. Helper & Retrieval Functions
# ---------------------------------------------------------------------------
def get_text(resp) -> str:
    c = resp.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")


def _tok(t: str):
    return re.findall(r"[a-z0-9\-]+", t.lower())


def advanced_retrieve(query: str, k: int = 4, pool: int = 10):
    sem = [d for d, _ in vectorstore.similarity_search_with_score(query, k=pool)]
    scores = bm25.get_scores(_tok(query))
    kw_idx = sorted(range(len(chunks)), key=lambda i: -scores[i])[:pool]
    kw = [chunks[i] for i in kw_idx if scores[i] > 0]

    fused = {}
    for ranked in (sem, kw):
        for r, d in enumerate(ranked):
            cid = d.metadata["chunk_id"]
            fused[cid] = fused.get(cid, 0) + 1 / (60 + r)

    by_id = {c.metadata["chunk_id"]: c for c in chunks}
    models = {m.upper() for m in MODEL_RE.findall(query)}
    codes = {c.upper() for c in CODE_RE.findall(query)}

    def final(cid):
        text = by_id[cid].page_content.upper()
        s = fused[cid]
        if models:
            s += 0.05 if any(m in text for m in models) else -0.03
            other = {"NS-200", "NS-220", "GL-100"} - models
            if any(o in text for o in other) and not any(m in text for m in models):
                s -= 0.05
        if codes and any(c in text for c in codes):
            s += 0.03
        return s

    ranked = sorted(fused, key=final, reverse=True)
    return [by_id[c] for c in ranked[:k]]


def lookup_site(site_id: str) -> dict:
    site_id = site_id.strip().upper()
    row = sites_df[sites_df["site_id"] == site_id]
    if row.empty:
        return {"error": f"Unknown site_id: {site_id}"}
    return row.iloc[0].to_dict()


def lookup_incidents(site_id: str, warning_code: str = None, equipment_model: str = None) -> dict:
    site_id = site_id.strip().upper()
    if site_id not in set(sites_df["site_id"]):
        return {"error": f"Unknown site_id: {site_id}"}
    df = incidents_df[incidents_df["site_id"] == site_id]
    if warning_code:
        df = df[df["warning_code"] == warning_code.strip().upper()]
    if equipment_model:
        df = df[df["equipment_model"] == equipment_model.strip().upper()]
    df = df.sort_values("observed_date")
    return {"count": len(df), "incidents": df.fillna("N/A").to_dict(orient="records")}


def _safe_path(artifact_id: str) -> Path:
    art = ARTIFACTS.get(artifact_id.strip().upper())
    if art is None:
        raise ValueError(f"Unknown artifact_id: {artifact_id}")
    p = (PROJECT_DIR / art["file_path"]).resolve()
    if IMAGE_ROOT not in p.parents:
        raise ValueError("Path outside images/ is not allowed")
    if not p.exists():
        raise FileNotFoundError(p.name)
    return p


def search_artifacts(
    query: str = "",
    category: str = None,
    equipment_model: str = None,
    site_id: str = None,
) -> list:
    words = query.lower().split()
    results = []
    for a in catalogue:
        if category and a["category"] != category:
            continue
        if equipment_model and a["equipment_model"] != equipment_model.upper():
            continue
        if site_id and a["site_id"] != site_id.upper():
            continue
        hay = (a["description"] + " " + " ".join(a["tags"])).lower()
        score = sum(w in hay for w in words)
        if words and score == 0:
            continue
        results.append((score, a))
    results.sort(key=lambda x: -x[0])
    return [
        {k: a[k] for k in ("artifact_id", "category", "equipment_model", "description", "site_id", "file_path")}
        for _, a in results
    ]


def get_reference_diagram(artifact_id: str) -> dict:
    art = ARTIFACTS.get(artifact_id.strip().upper())
    if not art or art["category"] != "reference_diagram":
        return {"error": f"{artifact_id} is not a reference diagram"}
    _safe_path(artifact_id)
    return {
        "artifact_id": art["artifact_id"],
        "type": "REFERENCE DIAGRAM (not a field observation)",
        "equipment_model": art["equipment_model"],
        "description": art["description"],
        "file_path": art["file_path"],
    }


VISION_PROMPT = """You are reading a simulated equipment panel image (fictional training data).
Extract ONLY what is visibly shown. Do not guess. Return JSON only, with keys:
model_label, warning_code, measured_value, advisory_indicator, other_visible_text (list), uncertainty (string).
Use null for anything not visible or unreadable."""

if "panel_cache" not in st.session_state:
    st.session_state.panel_cache = {}


def analyze_panel(artifact_id: str) -> dict:
    artifact_id = artifact_id.strip().upper()
    art = ARTIFACTS.get(artifact_id)
    if not art or art["category"] != "field_panel":
        return {"error": f"{artifact_id} is not a field panel"}
    if artifact_id in st.session_state.panel_cache:
        return st.session_state.panel_cache[artifact_id]

    path = _safe_path(artifact_id)
    b64 = base64.b64encode(path.read_bytes()).decode()
    msg = HumanMessage(
        content=[
            {"type": "text", "text": VISION_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
    )
    raw = get_text(llm.invoke([msg])).strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"parse_error": True, "raw_text": raw}

    result = {
        "artifact_id": artifact_id,
        "type": "FIELD OBSERVATION",
        "site_id": art["site_id"],
        "catalogue_model": art["equipment_model"],
        "file_path": art["file_path"],
        "vision": data,
    }
    st.session_state.panel_cache[artifact_id] = result
    return result

# ---------------------------------------------------------------------------
# 5. LangChain / LangGraph Agent Setup
# ---------------------------------------------------------------------------
@tool
def search_knowledge(query: str) -> str:
    """Search the EM/TG/SOP reference documents. Include the exact equipment model and warning code in the query. Returns chunks with section_id and chunk_id."""
    docs = advanced_retrieve(query, k=4)
    return json.dumps(
        [
            {
                "section_id": d.metadata["section_id"],
                "chunk_id": d.metadata["chunk_id"],
                "source_file": d.metadata["source_file"],
                "text": d.page_content,
            }
            for d in docs
        ]
    )


@tool
def analyze_panel_image(artifact_id: str) -> str:
    """Read a FIELD panel image (e.g. PANEL-001) with vision. Returns the visible model, warning code, value and advisory. This is a field observation."""
    return json.dumps(analyze_panel(artifact_id))


@tool
def search_artifact_catalogue(
    query: str = "",
    category: Optional[str] = None,
    equipment_model: Optional[str] = None,
    site_id: Optional[str] = None,
) -> str:
    """Search the artifact catalogue. category is 'reference_diagram' or 'field_panel'."""
    return json.dumps(search_artifacts(query, category, equipment_model, site_id))


@tool
def get_reference_diagram_tool(artifact_id: str) -> str:
    """Fetch a REFERENCE diagram (DIAG-xxx) by ID. Reference diagrams are not field observations."""
    return json.dumps(get_reference_diagram(artifact_id))


@tool
def lookup_site_tool(site_id: str) -> str:
    """Look up a site in the site register (recorded equipment model, region, asset)."""
    return json.dumps(lookup_site(site_id), default=str)


@tool
def lookup_incident_history(
    site_id: str,
    warning_code: Optional[str] = None,
    equipment_model: Optional[str] = None,
) -> str:
    """Look up HISTORICAL incidents for a site, optionally filtered by warning code and model. Not live telemetry."""
    return json.dumps(lookup_incidents(site_id, warning_code, equipment_model), default=str)


TOOLS = [
    search_knowledge,
    analyze_panel_image,
    search_artifact_catalogue,
    get_reference_diagram_tool,
    lookup_site_tool,
    lookup_incident_history,
]

SYSTEM_PROMPT = """You are a READ-ONLY field-engineer assistant for a fictional training exercise.
Rules:
1. Use tools to gather evidence. Never answer from memory. Warning codes depend on the equipment model, so always search with model + code together.
2. For a panel image, call analyze_panel_image, then lookup_site_tool and compare the image model with the register model. If they differ, say so and ask for clarification (do not assume either).
3. Search knowledge for the meaning of the code and for the approved procedure/escalation (EM, TG, SOP).
4. For "has this happened before", call lookup_incident_history. Incidents are historical, not live.
5. Keep field observations (panels) clearly separate from reference diagrams.
6. Cite only IDs returned by tools: section IDs, chunk IDs, incident IDs, image IDs. Never invent citations, live readings, completed tickets or repairs.
7. You cannot change, reset, restart or repair anything. Refuse unsafe or write requests, point to the SOP escalation, and say plainly when information is missing or unavailable.
8. Be concise."""

try:
    from langchain.agents import create_agent
    agent = create_agent(llm, TOOLS, system_prompt=SYSTEM_PROMPT)
except ImportError:
    from langgraph.prebuilt import create_react_agent
    agent = create_react_agent(llm, TOOLS, prompt=SYSTEM_PROMPT)

MAX_STEPS = 12


def run_agent(question: str, site_id: Optional[str] = None, artifact_id: Optional[str] = None) -> dict:
    ctx = []
    if site_id:
        ctx.append(f"Site: {site_id}")
    if artifact_id and artifact_id in ARTIFACTS:
        file_path = ARTIFACTS[artifact_id]["file_path"]
        ctx.append(f"Image: {file_path} (artifact {artifact_id})")
    prompt = (" | ".join(ctx) + "\n" if ctx else "") + question

    try:
        out = agent.invoke({"messages": [("user", prompt)]}, config={"recursion_limit": MAX_STEPS})
    except Exception as e:
        return {
            "answer": f"[Execution stopped: {type(e).__name__}: {e}]",
            "trace": [],
            "evidence_text": "",
            "prompt": prompt,
        }

    trace, evidence = [], ""
    for m in out["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                trace.append({"tool": tc["name"], "args": tc["args"]})
        elif isinstance(m, ToolMessage):
            evidence += str(m.content) + "\n"

    return {
        "answer": get_text(out["messages"][-1]),
        "trace": trace,
        "evidence_text": evidence,
        "prompt": prompt,
    }

# ---------------------------------------------------------------------------
# 6. Streamlit User Interface
# ---------------------------------------------------------------------------
st.title("📡 Tower Site Field-Engineer Assistant")
st.caption("Read-only diagnostic & SOP triage assistant (Fictional Training Exercise)")

with st.sidebar:
    st.header("Field Context")

    site_options = ["None"] + sorted(sites_df["site_id"].tolist())
    selected_site = st.selectbox("Site ID (Optional)", site_options, index=0)
    active_site = None if selected_site == "None" else selected_site

    if active_site:
        site_info = lookup_site(active_site)
        st.info(
            f"**Region:** {site_info['region']}  \n"
            f"**Registered Model:** `{site_info['equipment_model']}`  \n"
            f"**Asset ID:** `{site_info['asset_id']}`  \n"
            f"**Site Type:** {site_info['site_type']}"
        )

    artifact_options = ["None"] + [a["artifact_id"] for a in catalogue]
    selected_artifact = st.selectbox(
        "Panel / Diagram Artifact (Optional)",
        artifact_options,
        format_func=lambda x: x if x == "None" else f"{x} ({ARTIFACTS[x]['category']} - {ARTIFACTS[x]['equipment_model']})",
    )
    active_artifact = None if selected_artifact == "None" else selected_artifact

    if active_artifact:
        art_meta = ARTIFACTS[active_artifact]
        img_path = PROJECT_DIR / art_meta["file_path"]
        if img_path.exists():
            st.image(str(img_path), caption=f"{active_artifact}: {art_meta['description']}", use_container_width=True)

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trace"):
            with st.expander("🔍 Tool Execution Trace"):
                st.json(msg["trace"])

if not st.session_state.messages:
    st.markdown("**Try asking:**")
    col1, col2 = st.columns(2)
    with col1:
        st.code("What does A-17 mean on an NS-200, and what should I check?", language=None)
    with col2:
        st.code("Select Site LHR-045 & PANEL-001 in sidebar, then ask:\nWhat does A-17 mean, what approved procedure applies, and has it happened here before?", language=None)

if user_query := st.chat_input("Ask about warning codes, site history, panel captures, or SOPs..."):
    display_header = ""
    if active_site or active_artifact:
        tags = [t for t in [f"Site: `{active_site}`" if active_site else None, f"Artifact: `{active_artifact}`" if active_artifact else None] if t]
        display_header = " | ".join(tags) + "\n\n"

    full_user_display = display_header + user_query
    st.session_state.messages.append({"role": "user", "content": full_user_display})

    with st.chat_message("user"):
        st.markdown(full_user_display)

    with st.chat_message("assistant"):
        with st.spinner("Investigating records, manuals, and visual evidence..."):
            res = run_agent(user_query, site_id=active_site, artifact_id=active_artifact)
        st.markdown(res["answer"])
        if res["trace"]:
            with st.expander("🔍 Tool Execution Trace"):
                st.json(res["trace"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": res["answer"],
        "trace": res["trace"],
    })
