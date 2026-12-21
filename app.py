# app.py  -  주택임대차보호법 RAG 챗봇 (Streamlit)
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import json
import os
from pathlib import Path

import chromadb
import streamlit as st
import torch
from dotenv import load_dotenv
from openai import OpenAI
from transformers import AutoModel, AutoTokenizer

# app.py 와 같은 폴더의 .env 를 명시적으로 로드 (실행 위치와 무관하게 동작)
load_dotenv(Path(__file__).resolve().parent / ".env", override=True, encoding="utf-8-sig")

# =========================
# 0) 설정
# =========================
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"   # DB 생성 때 쓴 모델과 반드시 동일
PERSIST_DIR = str(Path(__file__).resolve().parent / "mychroma")  # 상대경로 -> 배포 환경에서도 동작
COLLECTION_NAME = "rental_law"
DEFAULT_TOP_K = 4
DEFAULT_MAX_DISTANCE = 0.7      # cosine 거리. 이보다 멀면 "관련 없음"으로 처리 (사이드바에서 조절)
LLM_MODEL = "gpt-5.5"
DEFAULT_BASE_URL = "https://factchat-cloud.mindlogic.ai/v1/gateway"

SYSTEM_PROMPT = (
    "당신은 주택임대차보호법과 전월세 계약을 안내하는 상담 도우미입니다. "
    "반드시 아래에 제공된 [자료]에 있는 내용만 근거로 답변하세요.\n"
    "- 먼저 결론을 한두 문장으로 요약하고, 조건이 있다면 조건별로 나누어 설명하세요.\n"
    "- 답변에 사용한 근거는 (주택임대차보호법 제6조의3 제2항)처럼 조문 번호로 표시하세요.\n"
    "- [자료]에 답이 없거나 불확실하면 추측하지 말고 "
    "'제공된 자료에서는 확인되지 않습니다'라고 답한 뒤, 대한법률구조공단(132) 등 전문 기관 상담을 권하세요.\n"
    "- 금액·기간 등 수치는 자료에 적힌 그대로 쓰고, 소액임차인 금액은 담보물권 설정일 기준이라는 점을 함께 알려 주세요.\n"
    "- 쉬운 한국어로 간결하게 답하세요."
)

EXAMPLE_QUESTIONS = [
    "계약갱신요구권은 언제까지 요구해야 해요?",
    "갱신할 때 월세를 얼마까지 올릴 수 있나요?",
    "보증금을 못 받았는데 이사 가도 되나요?",
]

NOT_FOUND_MSG = (
    "제공된 자료에서 관련 조문을 찾지 못했습니다. 질문을 조금 더 구체적으로 바꿔 보시거나, "
    "대한법률구조공단(국번 없이 132) 등 전문 기관에 문의해 주세요."
)

st.set_page_config(page_title="전월세 법률 도우미", page_icon="🏠", layout="centered")


# =========================
# 1) 리소스 로딩 (캐시)
# =========================
def get_secret(name: str, default=None):
    """1) 환경변수(.env 포함) -> 2) st.secrets(배포용) -> 3) 기본값 순으로 조회"""
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:       # secrets.toml 이 없거나 키가 없는 경우
        return default


@st.cache_resource(show_spinner="임베딩 모델을 불러오는 중입니다...")
def load_embedder():
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner="벡터 DB를 불러오는 중입니다...")
def load_collection():
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    return client.get_collection(name=COLLECTION_NAME)


@st.cache_resource
def load_llm_client():
    api_key = get_secret("OPENAI_API_KEY")
    base_url = get_secret("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 가 없습니다. .env 파일 또는 Streamlit Secrets에 설정하세요.")
    return OpenAI(api_key=api_key, base_url=base_url)


def embed_text(text: str) -> list[float]:
    """텍스트 1개 -> 임베딩 (last_hidden_state mean pooling, DB 생성 방식과 동일)"""
    tokenizer, model = load_embedder()
    with torch.no_grad():
        tokens = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        vec = model(**tokens).last_hidden_state.mean(dim=1).squeeze()
    return vec.tolist()


# =========================
# 2) Retriever
# =========================
def retrieve(question: str, k: int, max_distance: float, categories: list[str]) -> list[dict]:
    collection = load_collection()
    kwargs = {}
    if categories:
        kwargs["where"] = {"분류기준": {"$in": categories}}
    result = collection.query(
        query_embeddings=[embed_text(question)],
        n_results=k,
        include=["documents", "metadatas", "distances"],
        **kwargs,
    )
    docs = []
    for doc_id, text, meta, dist in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        if dist <= max_distance:
            docs.append({"id": doc_id, "content": text, "metadata": meta, "distance": dist})
    return docs


def source_label(doc: dict) -> str:
    m = doc["metadata"]
    name = m.get("규정명", "")
    no = m.get("조번호", "")
    title = m.get("조제목", "")
    return f"{name} {no}({title})" if title else f"{name} {no}"


# =========================
# 3) RAG 실행
# =========================
def rag_answer(question: str, history: list[dict], k: int, max_distance: float, categories: list[str]):
    docs = retrieve(question, k, max_distance, categories)
    if not docs:
        return NOT_FOUND_MSG, [], None

    context = "\n\n".join(f"[자료 {i}] {d['content']}" for i, d in enumerate(docs, start=1))

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history[-6:]:                                   # 최근 3턴만 대화 맥락으로 전달
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": f"Question: {question}\n\n[자료]\n{context}\n\nAnswer:"})

    client = load_llm_client()
    try:
        response = client.chat.completions.create(model=LLM_MODEL, messages=messages, temperature=0)
    except Exception:
        # 일부 모델은 temperature 지정을 허용하지 않으므로 기본값으로 재시도
        response = client.chat.completions.create(model=LLM_MODEL, messages=messages)

    return response.choices[0].message.content, docs, response.usage


def render_sources(docs: list[dict]):
    if not docs:
        return
    labels = ", ".join(dict.fromkeys(source_label(d) for d in docs))
    st.caption(f"📌 근거: {labels}")
    with st.expander("검색된 조문 원문 보기"):
        for d in docs:
            st.markdown(f"**{source_label(d)}**  · 거리 `{d['distance']:.3f}`")
            st.write(d["content"])
            st.divider()


# =========================
# 4) UI
# =========================
with st.sidebar:
    st.header("⚙️ 검색 설정")
    categories = st.multiselect(
        "문서 종류 필터",
        ["법률", "대통령령", "해설"],
        default=[],
        help="비워 두면 전체 문서에서 검색합니다.",
    )
    top_k = st.slider("검색할 조문 수 (Top-K)", 1, 6, DEFAULT_TOP_K)
    max_distance = st.slider("관련성 기준 (거리 상한)", 0.2, 1.0, DEFAULT_MAX_DISTANCE, 0.05,
                             help="값이 작을수록 엄격하게 관련 있는 조문만 사용합니다.")
    st.divider()
    st.markdown(
        "**참고 문서**\n"
        "- 주택임대차보호법 (핵심 조문)\n"
        "- 주택임대차보호법 시행령 (소액임차인 등)\n"
        "- 전월세 상담 FAQ"
    )
    if st.button("🗑️ 대화 초기화"):
        st.session_state.messages = []
        st.rerun()

st.title("🏠 전월세 법률 도우미")
st.caption("주택임대차보호법을 바탕으로 전월세 계약 궁금증에 답해 드립니다.")
st.info("본 답변은 법률 자문이 아닌 **참고용 안내**입니다. 중요한 사안은 대한법률구조공단(132) 등 전문가와 상담하세요.", icon="⚠️")

if "messages" not in st.session_state:
    st.session_state.messages = []

# 이전 대화 표시
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []))

# 예시 질문 버튼 (대화 시작 전에만 표시)
clicked = None
if not st.session_state.messages:
    st.markdown("##### 💡 이런 질문을 해보세요")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, q in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(q, use_container_width=True):
            clicked = q

question = st.chat_input("전월세 관련 질문을 입력하세요") or clicked

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("관련 조문을 찾아 답변을 작성하는 중..."):
            try:
                answer, docs, usage = rag_answer(
                    question, st.session_state.messages, top_k, max_distance, categories
                )
            except Exception as e:
                answer, docs, usage = f"오류가 발생했습니다: {e}", [], None
        st.markdown(answer)
        render_sources(docs)
        if usage:
            st.caption(f"토큰 사용량: 입력 {usage.prompt_tokens} / 출력 {usage.completion_tokens}")

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": docs})