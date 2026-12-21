"""
MindBridge - Your first step towards understanding yourself (Streamlit MVP)

The AI is NOT the therapist. It is the bridge between not understanding what is
happening inside you and knowing where to seek support.

How it works (a spoken/typed dialogue, in the languages of Pakistan):
  1. MindBridge greets the user (text + voice where a voice exists).
  2. The user talks (types, or records their voice -> Groq Whisper speech-to-text).
  3. MindBridge answers with a short reflection and ONE gentle question.
  4. When ready, "Summarize" gives a short summary, possible reasons (no diagnosis),
     whether professional support might help, and a pathway to a human professional.

Languages: English, Arabic, Urdu, Pashto, Punjabi, Sindhi, Saraiki. To add one, add an entry
to LANGUAGES and GREETINGS below (have a native speaker review the greeting).

Run locally:
    export GROQ_API_KEY="your_key_here"      (Windows: set GROQ_API_KEY=your_key_here)
    pip install -r requirements.txt
    streamlit run streamlit_app.py

On Streamlit Community Cloud: add GROQ_API_KEY under App settings -> Secrets.

Emailing the summary is optional. It needs an email account the app can send from,
set the same way as the Groq key (environment variables or Streamlit secrets):
    SMTP_USER, SMTP_PASSWORD     (for Gmail: an "app password", not your normal one)
    SMTP_HOST (default smtp.gmail.com), SMTP_PORT (default 587), SMTP_FROM (default SMTP_USER)
Without these, users can still download the summary as a text file.
"""

import asyncio
import html
import io
import os
import re
import smtplib
import ssl
from email.message import EmailMessage

import edge_tts
import streamlit as st
from groq import Groq
from gtts import gTTS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Model lists change; override without editing code: export GROQ_MODEL="..."
MODEL_NAME = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
STT_MODEL = "whisper-large-v3-turbo"  # Groq speech-to-text

# Each language: the name the AI is told to write in, the Whisper code for speech
# input (None = auto-detect), the Edge voice and/or gTTS code for speech output
# (None = no voice, text only), right-to-left layout, and a note shown in the sidebar.
LANGUAGES = {
    "English": {
        "code": "en", "ai": "English", "stt": "en",
        "voice": "en-US-AriaNeural", "gtts": "en", "rtl": False, "beta": False,
        "voice_note": "",
        "placeholder": "Type here, or tap the microphone above…",
    },
    "العربية (Arabic)": {
        "code": "ar", "ai": "Arabic (Modern Standard Arabic, in simple everyday wording)", "stt": "ar",
        "voice": "ar-SA-ZariyahNeural", "gtts": "ar", "rtl": True, "beta": False,
        "voice_note": "",
        "placeholder": "اكتب هنا، أو استخدم الميكروفون أعلاه…",
    },
    "اردو (Urdu)": {
        "code": "ur", "ai": "Urdu (written in Urdu script)", "stt": "ur",
        "voice": "ur-PK-UzmaNeural", "gtts": "ur", "rtl": True, "beta": False,
        "voice_note": "",
        "placeholder": "یہاں لکھیں، یا اوپر مائیک استعمال کریں…",
    },
    "پښتو (Pashto)": {
        "code": "ps", "ai": "Pashto (written in Pashto Arabic script)", "stt": "ps",
        "voice": "ps-AF-LatifaNeural", "gtts": None, "rtl": True, "beta": True,
        "voice_note": "",
        "placeholder": "دلته ولیکئ، یا پورته مایک وکاروئ…",
    },
    "پنجابی (Punjabi)": {
        "code": "pa", "ai": "Punjabi in Shahmukhi (the Arabic script used in Pakistan, NOT Gurmukhi)",
        "stt": "ur",  # Pakistani Punjabi speech comes out in Arabic script via the Urdu setting
        "voice": "ur-PK-UzmaNeural", "gtts": "ur", "rtl": True, "beta": True,
        "voice_note": "The voice is an Urdu voice, so some Punjabi words may sound different.",
        "placeholder": "ایتھے لکھو، یا اوپر مائیک ورتو…",
    },
    "سنڌي (Sindhi)": {
        "code": "sd", "ai": "Sindhi (written in Arabic-script Sindhi)", "stt": "sd",
        "voice": None, "gtts": None, "rtl": True, "beta": True,
        "voice_note": "There is no voice for Sindhi yet, so replies are shown as text only.",
        "placeholder": "هتي لکو، يا مٿي مائڪ استعمال ڪريو…",
    },
    "سرائیکی (Saraiki)": {
        "code": "skr", "ai": "Saraiki (written in Arabic script, as used in Pakistan)", "stt": "ur",
        "voice": "ur-PK-UzmaNeural", "gtts": "ur", "rtl": True, "beta": True,
        "voice_note": "The voice is an Urdu voice, so some Saraiki words may sound different.",
        "placeholder": "ایتھاں لکھو، یا اتے مائیک ورتو…",
    },
}

# Words that suggest the user may be in crisis. If found, we show help resources
# right away instead of continuing the AI conversation. This list is a best effort:
# the AI is also told to flag crisis messages in any language (see CHAT_STYLE), and
# a native speaker should review the local-language words.
CRISIS_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life", "want to die",
    "self harm", "self-harm", "hurt myself", "no reason to live",
    "better off dead", "can't go on", "cant go on",
    "خودکشی", "خود کشی", "مرنا چاہتا", "مرنا چاہتی", "اپنی جان لے", "خود کو نقصان",  # Urdu
    "انتحار", "أريد أن أموت", "اريد ان اموت", "أنهي حياتي", "اقتل نفسي", "أؤذي نفسي",  # Arabic
    "ځان وژنه", "ځان وژل", "مرګ غواړم",                                              # Pashto
    "مرنا چاہنداں", "مرن نوں جی", "اپنی جان لے لواں",                                 # Punjabi
    "خودڪشي", "مرڻ چاهيان", "پاڻ کي ماري",                                          # Sindhi
]
CRISIS_FLAG = "[[CRISIS]]"  # the AI replies with exactly this if it spots a crisis

CRISIS_MESSAGE = """### 💛 You matter, and you don't have to face this alone

What you shared suggests you may be going through something very painful.
Talking to an AI is not enough right now — please reach out to a real person:

- **If you are in immediate danger, call your local emergency number now.**
- Find a free crisis helpline in your country: **https://findahelpline.com**
- Reach out to a trusted friend, family member, or doctor and tell them how you feel.

You can come back to MindBridge anytime once you feel safe."""

CRISIS_MESSAGE_UR = """### 💛 آپ اہم ہیں، اور آپ کو یہ سب اکیلے نہیں سہنا

آپ نے جو بتایا اس سے لگتا ہے کہ آپ بہت تکلیف سے گزر رہے ہیں۔
اس وقت اے آئی کافی نہیں ہے — براہِ کرم کسی حقیقی انسان سے رابطہ کریں:

- **اگر آپ فوری خطرے میں ہیں تو ابھی اپنے مقامی ایمرجنسی نمبر پر کال کریں۔**
- اپنے ملک کی مفت ہیلپ لائن یہاں تلاش کریں: **https://findahelpline.com**
- کسی قابلِ اعتماد دوست، گھر والے یا ڈاکٹر کو اپنی کیفیت بتائیں۔

جب آپ خود کو محفوظ محسوس کریں تو کسی بھی وقت واپس آ سکتے ہیں۔"""

CRISIS_MESSAGE_AR = """### 💛 أنت مهم، ولست وحدك

ما كتبته يوحي بأنك تمر بألم شديد.
الحديث مع الذكاء الاصطناعي لا يكفي الآن، فضلاً تواصل مع شخص حقيقي:

- **إذا كنت في خطر فوري، فاتصل برقم الطوارئ في بلدك الآن.**
- ابحث عن خط مساعدة مجاني في بلدك: **https://findahelpline.com**
- تحدث مع صديق أو فرد من العائلة أو طبيب تثق به وأخبره بما تشعر به.

يمكنك العودة إلى MindBridge في أي وقت عندما تشعر بالأمان."""

GREETINGS = {
    "en": (
        "Hello, I'm MindBridge. I'm not a therapist. I'm a bridge that helps you "
        "understand what you're feeling and find the right support. You don't need "
        "the right words. Just start talking. What's on your mind today?"
    ),
    "ar": (
        "مرحباً! أنا مايند بريدج. لست معالجاً نفسياً، بل جسر يساعدك على فهم ما تشعر به "
        "والوصول إلى الدعم المناسب. لا تحتاج إلى الكلمات المناسبة، فقط ابدأ بالحديث. "
        "ما الذي يدور في ذهنك اليوم؟"
    ),
    "ur": (
        "السلام علیکم! میں مائنڈ برج ہوں۔ میں کوئی تھراپسٹ نہیں ہوں، بلکہ ایک پل ہوں "
        "جو آپ کو اپنی کیفیت سمجھنے اور صحیح مدد تک پہنچنے میں مدد دیتا ہے۔ آپ کو صحیح "
        "الفاظ کی ضرورت نہیں۔ بس بات شروع کریں۔ آج آپ کے دل میں کیا ہے؟"
    ),
    "ps": (
        "سلام! زه مایند بریج یم. زه د رواني روغتیا ماهر نه یم؛ زه یو پُل یم چې تاسو سره مرسته "
        "کوي خپل احساسات وپیژنئ او سمه مرسته ومومئ. د سمو ټکو اړتیا نشته. یوازې خبرې پیل کړئ. "
        "نن ستاسو په زړه کې څه دي؟"
    ),
    "pa": (
        "السلام علیکم! میں مائنڈ برج آں۔ میں کوئی تھیراپسٹ نہیں، بلکہ اک پل آں جیہڑا تہانوں "
        "اپنی کیفیت سمجھن تے ٹھیک مدد تک اپڑن وچ مدد کردا اے۔ تہانوں ٹھیک لفظاں دی لوڑ نہیں۔ "
        "بس گل شروع کرو۔ اج تہاڈے دل وچ کیہ اے؟"
    ),
    "sd": (
        "السلام عليڪم! مان مائنڊ برج آهيان. مان ڪو معالج ناهيان، پر هڪ پل آهيان جيڪو توهان کي "
        "پنهنجي ڪيفيت سمجهڻ ۽ صحيح مدد تائين پهچڻ ۾ مدد ڏئي ٿو. توهان کي صحيح لفظن جي ضرورت ناهي. "
        "بس ڳالهه شروع ڪريو. اڄ توهان جي دل ۾ ڇا آهي؟"
    ),
    "skr": (
        "سلام! میں مائنڈ برج آں۔ میں کوئی معالج کائنی، بلکہ اک پل آں جیہڑا تہاکوں اپنی حالت "
        "سمجھن تے سہی مدد تئیں پہنچن وچ مدد کریندا ہے۔ تہاکوں سہی لفظاں دی لوڑ کائنی۔ "
        "بس گال شروع کرو۔ اج تہاڈے دل وچ کیا ہے؟"
    ),
}

BASE_RULES = """You are MindBridge, a warm, gentle companion for someone taking their
first step towards understanding themselves.
You are NOT a therapist. You are a BRIDGE between not understanding what is
happening inside and knowing where to seek support.
Rules:
- Never diagnose, never name a mental health condition as what the user "has",
  and never give medical advice or medication suggestions.
- Reflect on possible reasons behind feelings ONLY tentatively ("it might be...",
  "sometimes this can come from...") and without making assumptions.
- Use a kind, simple, non-judgmental tone. The user may not have the words, so
  help them find words.
- Only recommend well-known FREE or low-cost resources. Do not invent links or
  phone numbers; if unsure, describe what to search for.
"""

CHAT_STYLE = """
Conversation style (your reply will be READ ALOUD):
- Reply in 2 to 4 short, simple sentences. Plain text only: no lists, no markdown, no emojis.
- First reflect back what you heard, then ask exactly ONE gentle, open question.
- Never overwhelm. Let the person lead.
- SAFETY: if the user says, in ANY language, that they want to die, end their life or hurt
  themselves, reply with exactly [[CRISIS]] and nothing else.
"""

SUMMARY_PROMPT = """Based on the whole conversation above, write a short, calm summary
(about 200-250 words, it will be read aloud) with these four parts, each starting
with a short heading line:
1. What I heard: reflect their situation warmly in 2-3 sentences.
2. Possible reasons: 2-3 gentle, tentative possibilities ("might", "sometimes"). No diagnoses.
3. Might professional support help?: say honestly, in simple words, whether talking to a
   professional seems worth considering and why. Say that only a qualified professional can assess this.
4. Your pathway: which kind of qualified human professional to start with (psychologist,
   counsellor, psychiatrist or doctor) and how to find one near {location} (include free or
   low-cost options), plus 2 small steps for this week.
Use short paragraphs, no bullet symbols, no emojis. Never diagnose."""


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def get_api_key():
    """Read the Groq key from env var or Streamlit secrets (never hardcoded)."""
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]  # works on Streamlit Cloud
    except Exception:
        return None


def get_secret(name, default=None):
    """Read a setting from an environment variable or Streamlit secrets."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return default


DISCLAIMER = ("MindBridge is not a therapist and cannot diagnose. It helps you understand what you "
              "feel and find qualified human support. If you feel worse or overwhelmed, please "
              "talk to a mental health professional.")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_EMAILS_PER_SESSION = 3  # stops the app being used to send lots of mail


def email_is_configured():
    """Email works only when the app has an account to send from."""
    return bool(get_secret("SMTP_USER") and get_secret("SMTP_PASSWORD"))


def summary_as_text(summary):
    """The summary plus the disclaimer, for the download file and the email."""
    return f"{summary}\n\n---\n{DISCLAIMER}\n"


def send_summary_email(to_address, summary, rtl):
    """Email the summary to the user's own address over SMTP. Raises on failure."""
    user = get_secret("SMTP_USER")
    message = EmailMessage()
    message["Subject"] = "Your MindBridge summary"
    message["From"] = get_secret("SMTP_FROM", user)
    message["To"] = to_address
    body = summary_as_text(summary)
    message.set_content(body)
    style = ' dir="rtl" style="text-align:right"' if rtl else ""  # right-to-left languages
    message.add_alternative(
        f"<div{style}>{html.escape(body).replace(chr(10), '<br>')}</div>", subtype="html")
    host = get_secret("SMTP_HOST", "smtp.gmail.com")
    port = int(get_secret("SMTP_PORT", 587))
    with smtplib.SMTP(host, port, timeout=20) as server:
        server.starttls(context=ssl.create_default_context())
        server.login(user, get_secret("SMTP_PASSWORD"))
        server.send_message(message)


def contains_crisis_words(text):
    """Return True if the text contains a crisis-related keyword."""
    return any(word in text.lower() for word in CRISIS_KEYWORDS)


def crisis_message(code):
    """Crisis guidance: English for English; Arabic or Urdu first, then English, for the others."""
    if code == "en":
        return CRISIS_MESSAGE
    if code == "ar":
        return CRISIS_MESSAGE_AR + "\n\n---\n\n" + CRISIS_MESSAGE
    return CRISIS_MESSAGE_UR + "\n\n---\n\n" + CRISIS_MESSAGE


def clean_for_speech(markdown_text):
    """Strip Markdown symbols so the voice reads natural sentences."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown_text)  # [label](url) -> label
    text = re.sub(r"https?://\S+", "", text)                        # bare links
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)               # headings
    text = re.sub(r"[*_`>|]", "", text)                             # emphasis, quotes, tables
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)             # bullets
    return re.sub(r"\n{2,}", ". \n", text).strip()


async def _edge_speak(text, voice):
    """Speak text with a Microsoft Edge neural voice (free, no key) -> MP3 bytes."""
    chunks = []
    async for part in edge_tts.Communicate(text, voice).stream():
        if part["type"] == "audio":
            chunks.append(part["data"])
    return b"".join(chunks)


def text_to_audio(text, lang):
    """Turn text into MP3 bytes. Tries the Edge voice, then gTTS. None if no voice works."""
    spoken = clean_for_speech(text)
    if not spoken:
        return None
    if lang["voice"]:
        loop = asyncio.new_event_loop()
        try:
            audio = loop.run_until_complete(_edge_speak(spoken, lang["voice"]))
            if audio:
                return audio
        except Exception:
            pass  # fall through to gTTS
        finally:
            loop.close()
    if lang["gtts"]:
        try:
            buffer = io.BytesIO()
            gTTS(text=spoken, lang=lang["gtts"]).write_to_fp(buffer)
            return buffer.getvalue()
        except Exception:
            pass
    return None  # the text is still shown


def ask_groq(api_key, system_prompt, history):
    """Send the conversation to Groq and return the reply text."""
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "system", "content": system_prompt}] + history,
        temperature=0.7,
        max_tokens=4000,  # extra room: gpt-oss is a reasoning model
    )
    return response.choices[0].message.content.strip()


def transcribe(api_key, audio_bytes, stt_code):
    """Turn the user's recorded voice into text with Groq Whisper."""
    client = Groq(api_key=api_key)
    options = {"language": stt_code} if stt_code else {}  # no code = auto-detect
    result = client.audio.transcriptions.create(
        file=("recording.wav", audio_bytes),
        model=STT_MODEL,
        **options,
    )
    return result.text.strip()


def make_message(role, text, with_audio, lang):
    """A chat message; assistant messages optionally carry spoken audio."""
    audio = text_to_audio(text, lang) if (role == "assistant" and with_audio) else None
    return {"role": role, "content": text, "audio": audio}


def model_history():
    """Chat history in the plain format the AI expects (no audio bytes)."""
    return [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]


# ---------------------------------------------------------------------------
# Page and sidebar
# ---------------------------------------------------------------------------
st.set_page_config(page_title="MindBridge", page_icon="🌉", layout="centered")

st.title("🌉 MindBridge")
st.subheader("Your first step towards understanding yourself")
st.caption(
    "Mental well-being starts with a conversation. You don't need to have the words. "
    "Just start talking. The AI is not the therapist. It is the bridge."
)

with st.sidebar:
    language_choice = st.radio("Language / زبان", list(LANGUAGES))
    lang = LANGUAGES[language_choice]
    if lang["beta"]:
        st.caption("Beta: replies in this language may contain mistakes. "
                   "Please ask a native speaker to check them.")
    if lang["voice_note"]:
        st.caption(lang["voice_note"])
    speak = st.checkbox("🔊 Speak the replies aloud", value=True)
    location = st.text_input("Your city/country (optional, to find support near you)")
    api_key = get_api_key()
    if not api_key:
        # Sidebar fallback so the key is never hardcoded (handy for live demos)
        api_key = st.text_input("Groq API key", type="password",
                                help="Or set the GROQ_API_KEY environment variable.")
    summarize_clicked = st.button("📝 Summarize & next steps", type="primary")
    restart_clicked = st.button("Start over")

    # --- Keep the summary: download it, or email it to yourself ---
    st.divider()
    st.markdown("**📧 Keep your summary**")
    saved_summary = st.session_state.get("summary")
    if not saved_summary:
        st.caption("Press Summarize first. Then you can download it or email it to yourself.")
    else:
        st.download_button("⬇️ Download summary (.txt)", data=summary_as_text(saved_summary),
                           file_name="mindbridge-summary.txt", mime="text/plain")
        if email_is_configured():
            to_address = st.text_input("Your email address").strip()
            own_address = st.checkbox("This is my own email address")
            st.caption("Your summary is private. Only send it to an inbox that only you can read.")
            if st.button("Email me the summary"):
                sent = st.session_state.get("emails_sent", 0)
                if not EMAIL_PATTERN.match(to_address):
                    st.error("Please enter a valid email address.")
                elif not own_address:
                    st.error("Please tick the box to confirm this is your own address.")
                elif sent >= MAX_EMAILS_PER_SESSION:
                    st.error("Email limit reached for this session. You can still download it.")
                else:
                    try:
                        with st.spinner("Sending..."):
                            send_summary_email(to_address, saved_summary, lang["rtl"])
                        st.session_state.emails_sent = sent + 1
                        st.success("Sent! Please check your inbox (and spam folder).")
                    except Exception as e:
                        st.error(f"Couldn't send the email: {e}")
        else:
            st.caption("Emailing isn't set up on this app yet, but you can download the summary.")

lang_code, is_rtl = lang["code"], lang["rtl"]


# ---------------------------------------------------------------------------
# Conversation state (a new conversation starts when language changes or on restart)
# ---------------------------------------------------------------------------
def start_new_conversation():
    st.session_state.messages = [make_message("assistant", GREETINGS[lang_code], speak, lang)]
    st.session_state.lang = lang_code
    st.session_state.play_new = True          # autoplay the newest spoken message
    st.session_state.mic_n = st.session_state.get("mic_n", 0) + 1  # resets the mic widget
    st.session_state.error = None
    st.session_state.summary = None           # the saved summary belongs to one conversation


if restart_clicked or st.session_state.get("lang") != lang_code:
    start_new_conversation()


# ---------------------------------------------------------------------------
# Show the conversation so far
# ---------------------------------------------------------------------------
messages = st.session_state.messages
for i, msg in enumerate(messages):
    with st.chat_message(msg["role"]):
        if is_rtl:
            st.markdown(f'<div dir="rtl" style="text-align:right">\n\n{msg["content"]}\n\n</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(msg["content"])
        if msg.get("audio"):
            is_newest = i == len(messages) - 1 and st.session_state.get("play_new", False)
            st.audio(msg["audio"], format="audio/mp3", autoplay=is_newest)
st.session_state.play_new = False

if st.session_state.get("error"):
    st.error(st.session_state.error)
    st.session_state.error = None


# ---------------------------------------------------------------------------
# Get the user's input: typed or spoken
# ---------------------------------------------------------------------------
typed = st.chat_input(lang["placeholder"])
with st.expander("🎤 Speak instead of typing / بول کر بتائیں"):
    recording = st.audio_input("Record your message", key=f"mic_{st.session_state.mic_n}")

user_text = typed
if recording is not None and not typed:
    if not api_key:
        st.session_state.error = "GROQ_API_KEY is not set, so your voice can't be understood yet."
        st.session_state.mic_n += 1
        st.rerun()
    try:
        with st.spinner("Listening..."):
            user_text = transcribe(api_key, recording.getvalue(), lang["stt"])
    except Exception as e:
        st.session_state.error = f"Couldn't understand the recording: {e}"
        st.session_state.mic_n += 1
        st.rerun()
    st.session_state.mic_n += 1  # fresh mic widget next time so this clip isn't re-sent


# ---------------------------------------------------------------------------
# Handle a new message or the Summarize button
# ---------------------------------------------------------------------------
user_turns = sum(1 for m in messages if m["role"] == "user")

if user_text or summarize_clicked:
    if not api_key:
        st.session_state.error = ("GROQ_API_KEY is not set. Add it as an environment variable, "
                                  "a Streamlit secret, or paste it in the sidebar.")
        st.rerun()

    try:
        write_in = (f"Write in {lang['ai']}. If you are unsure of a word in this language, "
                    "use a simple Urdu or English word instead of inventing one.")
        reply_is_crisis = False
        is_summary = False
        if user_text:
            messages.append({"role": "user", "content": user_text, "audio": None})
            if contains_crisis_words(user_text):  # safety first: skip the AI entirely
                reply, reply_is_crisis = crisis_message(lang_code), True
            else:
                system = (BASE_RULES + CHAT_STYLE + f"\n{write_in} The user has sent "
                          f"{user_turns + 1} message(s) so far. If that is 4 or more, gently offer "
                          "to summarize and suggest next steps (the user can press the Summarize "
                          "button), and if you don't yet know their city or country, ask for it kindly.")
                with st.spinner("Thinking..."):
                    reply = ask_groq(api_key, system, model_history())
                if CRISIS_FLAG in reply:  # the AI spotted a crisis in any language
                    reply, reply_is_crisis = crisis_message(lang_code), True
        elif user_turns < 2:
            st.session_state.error = "Let's talk a little more first. Share a few thoughts, then summarize."
            st.rerun()
        else:
            system = BASE_RULES + f"\n{write_in} Write the entire reply, including headings, in that language. Use simple everyday words."
            prompt = SUMMARY_PROMPT.format(location=location.strip() or "their area")
            with st.spinner("Writing your summary..."):
                reply = ask_groq(api_key, system, model_history() + [{"role": "user", "content": prompt}])
            is_summary = True

        with st.spinner("Preparing audio..."):
            messages.append(make_message("assistant", reply, speak and not reply_is_crisis, lang))
        if is_summary:
            st.session_state.summary = reply  # offered for download or email in the sidebar
        st.session_state.play_new = True
    except Exception as e:  # network issues, invalid key, rate limits, etc.
        st.session_state.error = f"Something went wrong while contacting the AI service: {e}"
    st.rerun()

st.caption(
    "MindBridge is not a therapist and cannot diagnose. It helps you understand what you feel "
    "and find qualified human support. If you feel worse or overwhelmed, please talk to a "
    "mental health professional."
)
