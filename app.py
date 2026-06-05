import streamlit as st
import requests
import os
import struct
import base64
import time
from io import BytesIO
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ── 페이지 설정 ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="텍스트 번역기",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    /* 헤더 */
    .app-header {
        background: linear-gradient(135deg, #1e40af 0%, #7c3aed 100%);
        padding: 24px 32px;
        border-radius: 16px;
        margin-bottom: 28px;
        color: white;
    }
    .app-header h1 { margin: 0; font-size: 1.8rem; }
    .app-header p  { margin: 4px 0 0; color: #bfdbfe; font-size: 0.9rem; }

    /* 섹션 카드 */
    .section-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 20px;
    }

    /* 요약 번호 */
    .summary-row {
        display: flex;
        align-items: flex-start;
        gap: 14px;
        margin-bottom: 12px;
        font-size: 0.97rem;
        line-height: 1.6;
    }
    .summary-num {
        min-width: 28px; height: 28px;
        border-radius: 50%;
        background: linear-gradient(135deg,#4f46e5,#7c3aed);
        color: white;
        font-size: 0.8rem;
        font-weight: 700;
        display: flex; align-items: center; justify-content: center;
        flex-shrink: 0;
    }

    /* 화살표 */
    .lang-arrow {
        text-align: center;
        font-size: 1.6rem;
        color: #6366f1;
        padding-top: 32px;
    }

    /* Streamlit 기본 패딩 줄이기 */
    .block-container { padding-top: 1.5rem !important; }

    /* 버튼 */
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)

# ── 세션 상태 초기화 ──────────────────────────────────────────────────
defaults = {
    "source_text": "",
    "source_name": "",
    "translated_text": "",
    "summary_lines": [],
    "tts_wav": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── 헬퍼 함수 ────────────────────────────────────────────────────────

def split_chunks(text: str, max_len: int = 450) -> list[str]:
    paragraphs = text.split("\n")
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 > max_len and current:
            chunks.append(current.strip())
            current = para
        else:
            current = (current + "\n" + para) if current else para
    if current.strip():
        chunks.append(current.strip())

    result = []
    for chunk in chunks:
        if len(chunk) <= max_len:
            result.append(chunk)
        else:
            for i in range(0, len(chunk), max_len):
                result.append(chunk[i : i + max_len])
    return [c for c in result if c]


def translate_chunk(text: str, src: str, tgt: str) -> str:
    lang_pair = f"autodetect|{tgt}" if src == "auto" else f"{src}|{tgt}"
    url = (
        "https://api.mymemory.translated.net/get"
        f"?q={requests.utils.quote(text)}&langpair={lang_pair}"
    )
    res = requests.get(url, timeout=10)
    res.raise_for_status()
    data = res.json()
    if str(data.get("responseStatus")) != "200":
        raise ValueError(data.get("responseDetails", "번역 실패"))
    return data["responseData"]["translatedText"]


def call_gemini_summary(text: str) -> str:
    prompt = (
        "다음 텍스트를 핵심 내용 위주로 한국어 3줄로 요약해줘. "
        "각 줄은 번호 없이 한 문장씩 작성해. 줄 구분은 줄바꿈으로 해줘.\n\n"
        f"텍스트:\n{text[:6000]}"
    )
    res = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 300},
        },
        timeout=30,
    )
    res.raise_for_status()
    return res.json()["candidates"][0]["content"]["parts"][0]["text"]


def parse_summary(raw: str) -> list[str]:
    lines = [
        line.lstrip("0123456789.-*• ").strip()
        for line in raw.split("\n")
        if line.strip()
    ]
    return lines[:3]


def call_gemini_tts(text: str, voice: str = "Kore") -> BytesIO:
    res = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash-preview-tts:generateContent?key={GEMINI_API_KEY}",
        json={
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": voice}
                    }
                },
            },
        },
        timeout=60,
    )
    res.raise_for_status()
    data = res.json()
    b64 = data["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
    return pcm_to_wav(base64.b64decode(b64))


def pcm_to_wav(pcm: bytes, rate: int = 24000, ch: int = 1, bits: int = 16) -> BytesIO:
    byte_rate = rate * ch * bits // 8
    block_align = ch * bits // 8
    size = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + size,
        b"WAVE",
        b"fmt ", 16,
        1, ch, rate, byte_rate, block_align, bits,
        b"data", size,
    )
    buf = BytesIO(header + pcm)
    buf.seek(0)
    return buf


# ── 언어 목록 ────────────────────────────────────────────────────────
SRC_LANGS = {
    "자동 감지": "auto", "영어": "en", "일본어": "ja",
    "중국어": "zh", "프랑스어": "fr", "독일어": "de",
    "스페인어": "es", "러시아어": "ru", "아랍어": "ar",
    "포르투갈어": "pt", "이탈리아어": "it",
}
TGT_LANGS = {"한국어": "ko", "영어": "en", "일본어": "ja", "중국어": "zh"}
TTS_VOICES = {
    "Kore (기본)": "Kore",
    "Aoede (여성)": "Aoede",
    "Charon (남성)": "Charon",
    "Fenrir (남성)": "Fenrir",
    "Puck (밝은)": "Puck",
    "Orbit (차분)": "Orbit",
}

# ════════════════════════════════════════════════════════════════════
# UI
# ════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="app-header">
  <h1>🌐 텍스트 번역기</h1>
  <p>파일 업로드 또는 직접 텍스트 입력 · Gemini 2.5 Flash 요약 · TTS 음성 출력</p>
</div>
""", unsafe_allow_html=True)

# ── 입력 섹션 ────────────────────────────────────────────────────────
tab_file, tab_text = st.tabs(["📄 파일 업로드", "✏️ 텍스트 직접 입력"])

with tab_file:
    uploaded = st.file_uploader(
        "텍스트 파일을 업로드하세요",
        type=["txt", "md", "csv", "log", "json", "xml", "html",
              "htm", "srt", "vtt", "yaml", "yml", "ini", "cfg",
              "py", "js", "ts", "java", "cs"],
        label_visibility="collapsed",
    )
    if uploaded is not None:
        content = uploaded.read().decode("utf-8", errors="replace")
        st.session_state.source_text = content
        st.session_state.source_name = uploaded.name
        st.info(f"📎 **{uploaded.name}** | {len(content):,}자 | {uploaded.size / 1024:.1f} KB")

with tab_text:
    typed = st.text_area(
        "번역할 텍스트를 입력하세요",
        placeholder="예) Hello, world! This is a translation test.",
        height=160,
        key="direct_input",
        label_visibility="collapsed",
    )
    if typed:
        st.session_state.source_text = typed
        st.session_state.source_name = ""
        st.caption(f"📝 {len(typed):,}자 입력됨")

# ── 언어 선택 & 번역 버튼 ─────────────────────────────────────────────
st.write("")
c1, c2, c3, c4 = st.columns([3, 0.6, 3, 2.5])

with c1:
    src_label = st.selectbox("🔤 원본 언어", list(SRC_LANGS.keys()), index=0)
with c2:
    st.markdown('<div class="lang-arrow">→</div>', unsafe_allow_html=True)
with c3:
    tgt_label = st.selectbox("🇰🇷 번역 언어", list(TGT_LANGS.keys()), index=0)
with c4:
    st.write("")
    translate_btn = st.button(
        "✨ 번역하기",
        type="primary",
        disabled=not st.session_state.source_text.strip(),
        use_container_width=True,
    )

# ── 번역 실행 ─────────────────────────────────────────────────────────
if translate_btn:
    src_code = SRC_LANGS[src_label]
    tgt_code = TGT_LANGS[tgt_label]
    text = st.session_state.source_text.strip()

    chunks = split_chunks(text)
    results = []
    failed = 0

    progress_bar = st.progress(0, text="번역 준비 중…")
    status_text  = st.empty()

    for i, chunk in enumerate(chunks):
        progress_bar.progress(i / len(chunks), text=f"번역 중… ({i+1} / {len(chunks)})")
        try:
            results.append(translate_chunk(chunk, src_code, tgt_code))
        except Exception:
            results.append(chunk)
            failed += 1
        if i < len(chunks) - 1:
            time.sleep(0.3)

    progress_bar.progress(1.0, text="번역 완료!")
    time.sleep(0.4)
    progress_bar.empty()

    st.session_state.translated_text = "\n".join(results)
    st.session_state.summary_lines = []
    st.session_state.tts_wav = None

    if failed:
        st.warning(f"번역 완료 ({failed}개 청크 실패 — 원문 유지됨)")
    else:
        st.success("번역이 완료되었습니다! 🎉")

# ── 결과 표시 ─────────────────────────────────────────────────────────
if st.session_state.translated_text:
    st.divider()

    col_src, col_tgt = st.columns(2)

    with col_src:
        st.subheader("원본 텍스트")
        src_len = len(st.session_state.source_text)
        st.caption(f"{src_len:,}자")
        st.text_area(
            "source",
            value=st.session_state.source_text,
            height=380,
            disabled=True,
            label_visibility="collapsed",
            key="src_display",
        )

    with col_tgt:
        st.subheader("번역 결과")
        tgt_len = len(st.session_state.translated_text)
        st.caption(f"{tgt_len:,}자")
        st.text_area(
            "target",
            value=st.session_state.translated_text,
            height=380,
            disabled=True,
            label_visibility="collapsed",
            key="tgt_display",
        )

        fname = (
            st.session_state.source_name.rsplit(".", 1)[0] + "_ko.txt"
            if st.session_state.source_name
            else "translated_ko.txt"
        )
        st.download_button(
            "⬇️ 번역 파일 저장",
            data=st.session_state.translated_text,
            file_name=fname,
            mime="text/plain",
            use_container_width=True,
        )

    # ── 3줄 요약 + TTS ───────────────────────────────────────────────
    st.divider()
    st.subheader("📝 3줄 요약 & 🔊 TTS")
    st.caption("Gemini 2.5 Flash로 요약 · Gemini 2.5 Flash Preview TTS로 음성 생성")

    s1, s2, _ = st.columns([2.5, 2, 4])
    with s1:
        summary_btn = st.button("📝 요약 생성", use_container_width=True)
    with s2:
        voice_label = st.selectbox(
            "음성 선택",
            list(TTS_VOICES.keys()),
            index=0,
            label_visibility="collapsed",
        )

    if summary_btn:
        if not GEMINI_API_KEY:
            st.error("`.env` 파일에 GEMINI_API_KEY가 없습니다.")
        else:
            with st.spinner("Gemini 2.5 Flash로 요약 중…"):
                try:
                    raw = call_gemini_summary(st.session_state.translated_text)
                    st.session_state.summary_lines = parse_summary(raw)
                except Exception as e:
                    st.error(f"요약 실패: {e}")

            if st.session_state.summary_lines:
                with st.spinner("Gemini TTS로 음성 생성 중…"):
                    try:
                        wav = call_gemini_tts(
                            " ".join(st.session_state.summary_lines),
                            TTS_VOICES[voice_label],
                        )
                        st.session_state.tts_wav = wav
                    except Exception as e:
                        st.error(f"TTS 실패: {e}")

    # 요약 결과
    if st.session_state.summary_lines:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        for i, line in enumerate(st.session_state.summary_lines, 1):
            st.markdown(
                f'<div class="summary-row">'
                f'<div class="summary-num">{i}</div>'
                f'<div>{line}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # TTS 오디오
    if st.session_state.tts_wav is not None:
        st.session_state.tts_wav.seek(0)
        st.audio(st.session_state.tts_wav, format="audio/wav", autoplay=True)

    # TTS 재생성 (음성 변경 후)
    if st.session_state.summary_lines and st.session_state.tts_wav is not None:
        if st.button("🔄 다른 음성으로 재생성"):
            with st.spinner("TTS 재생성 중…"):
                try:
                    wav = call_gemini_tts(
                        " ".join(st.session_state.summary_lines),
                        TTS_VOICES[voice_label],
                    )
                    st.session_state.tts_wav = wav
                    st.rerun()
                except Exception as e:
                    st.error(f"TTS 실패: {e}")
