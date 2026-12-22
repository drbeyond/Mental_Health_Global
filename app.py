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
    password = get_secret("SMTP_PASSWORD")
    context = ssl.create_default_context()

    def deliver(use_ssl, use_port):
        # Port 465 starts encrypted (SSL); port 587 starts plain and upgrades (STARTTLS)
        if use_ssl:
            server = smtplib.SMTP_SSL(host, use_port, timeout=20, context=context)
        else:
            server = smtplib.SMTP(host, use_port, timeout=20)
        with server:
            if not use_ssl:
                server.starttls(context=context)
            server.login(user, password)
            server.send_message(message)

    try:
        deliver(port == 465, port)
    except smtplib.SMTPServerDisconnected:
        # "Connection unexpectedly closed" usually means the wrong port/encryption pair:
        # try the other standard one before giving up.
        deliver(port != 465, 465 if port != 465 else 587)


def test_email_settings():
    """Connect and log in on each standard port WITHOUT sending anything.
    Returns a list of (ok, text) lines saying exactly what was tried and what failed."""
    user = get_secret("SMTP_USER")
    password = get_secret("SMTP_PASSWORD")
    host = str(get_secret("SMTP_HOST", "smtp.gmail.com")).strip()
    lines = []
    if not user or not password:
        return [(False, "SMTP_USER or SMTP_PASSWORD is missing in the secrets.")]
    lines.append((True, f"Settings: host={host!r}, user={user!r}, "
                        f"password length={len(str(password))} characters "
                        f"(a Gmail app password is 16, without spaces)."))
    if any(c in host for c in ":/ @"):
        lines.append((False, "SMTP_HOST looks wrong: it must be only a host name such as "
                             "smtp.gmail.com (no port, no spaces, no https://)."))
    context = ssl.create_default_context()
    for use_ssl, port in ((False, 587), (True, 465)):
        mode = "SSL" if use_ssl else "STARTTLS"
        step = "connecting"
        try:
            if use_ssl:
                server = smtplib.SMTP_SSL(host, port, timeout=15, context=context)
            else:
                server = smtplib.SMTP(host, port, timeout=15)
            with server:
                if not use_ssl:
                    step = "starting encryption (STARTTLS)"
                    server.starttls(context=context)
                step = "logging in"
                server.login(user, password)
            lines.append((True, f"Port {port} ({mode}): connected and logged in. This works."))
        except Exception as e:  # show the real error, that is the point of this test
            lines.append((False, f"Port {port} ({mode}) failed while {step}: "
                                 f"{type(e).__name__}: {e}"))
    return lines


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
# Look and feel
# ---------------------------------------------------------------------------
STYLE = """
<style>
.stApp { background: linear-gradient(180deg, #EAF7F4 0%, #F6F2FF 55%, #FFF6EC 100%); color: #12263A; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.5rem; max-width: 820px; }

/* Hero banner */
.mb-hero { background: linear-gradient(135deg, #17696B 0%, #3D5AFE 100%); color: #fff;
  border-radius: 28px; padding: 28px 32px; text-align: center;
  box-shadow: 0 12px 30px rgba(61, 90, 254, 0.25); margin-bottom: 18px; }
.mb-hero .mb-bridge { font-size: 54px; line-height: 1; }
.mb-hero h1 { color: #fff; margin: 6px 0 2px; font-size: 2.6rem; padding: 0; }
.mb-hero .mb-tag { font-size: 1.25rem; font-weight: 700; margin: 0 0 8px; color: #C9F5EE; }
.mb-hero .mb-sub { font-size: 1.02rem; margin: 0; opacity: 0.95; }

/* Step tracker */
.mb-steps { display: flex; gap: 8px; margin: 14px 0 6px; flex-wrap: wrap; }
.mb-step { flex: 1; min-width: 120px; text-align: center; padding: 9px 6px; border-radius: 999px;
  background: #fff; color: #6B7C8C; border: 2px solid #DCE6EA; font-weight: 700; font-size: 0.95rem; }
.mb-step.done { background: #D7F3E3; color: #1D7A4D; border-color: #A8E2C2; }
.mb-step.active { background: linear-gradient(135deg, #FF8A5B, #FF5F8F); color: #fff; border-color: transparent;
  box-shadow: 0 6px 16px rgba(255, 95, 143, 0.35); }

/* Chat bubbles */
div[data-testid="stChatMessage"] { border-radius: 22px; padding: 14px 18px; margin-bottom: 10px;
  background: #FFFFFF; border: 2px solid #CFE9E5; box-shadow: 0 4px 12px rgba(23, 105, 107, 0.07); }
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: #FFF3D6; border-color: #FFD98A; }

/* Buttons */
.stButton > button, .stDownloadButton > button { border-radius: 16px; font-weight: 700; border: 2px solid #CFE9E5; }
.stButton > button[kind="primary"] { background: linear-gradient(135deg, #17696B, #3D5AFE); color: #fff;
  border: none; padding: 0.7rem 1rem; font-size: 1.1rem; box-shadow: 0 8px 18px rgba(61, 90, 254, 0.28); }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #3D5AFE; color: #3D5AFE; }
.stButton > button[kind="primary"]:hover { color: #fff; filter: brightness(1.08); }

/* Language chips */
button[data-testid="stBaseButton-pills"], button[data-testid="stBaseButton-pillsActive"] { border-radius: 999px; font-weight: 700; }

/* Hint text and cards */
.mb-hint { font-weight: 700; color: #17696B; margin: 8px 0 4px; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 22px; background: #FFFFFFCC; }
.mb-foot { text-align: center; color: #6B7C8C; font-size: 0.85rem; margin-top: 18px; }
</style>
"""

HERO = (
    '<div class="mb-hero"><div class="mb-bridge">🌉</div><h1>MindBridge</h1>'
    '<p class="mb-tag">Your first step towards understanding yourself</p>'
    '<p class="mb-sub">Mental well-being starts with a conversation. '
    "You don't need to have the words. Just start talking.</p></div>"
)

STEPS = ["💬 Talk", "🪞 Reflect", "📝 Summarize", "🤝 Connect"]
MOODS = [("😊", "okay"), ("😟", "anxious"), ("😢", "sad"), ("😴", "tired"), ("😠", "angry"), ("🤷", "unsure")]

st.set_page_config(page_title="MindBridge", page_icon="🌉", layout="centered")
st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(HERO, unsafe_allow_html=True)

# Language chips, then the voice switch, right at the top so they are easy to find
picked = st.pills("Choose your language · اپنی زبان چنیں", list(LANGUAGES),
                  default="English", selection_mode="single")
speak = st.toggle("🔊 Read the replies aloud", value=True)
language_choice = picked or st.session_state.get("language_label", "English")
st.session_state.language_label = language_choice  # if a chip is un-ticked, keep the last language
lang = LANGUAGES[language_choice]
lang_code, is_rtl = lang["code"], lang["rtl"]
if lang["beta"]:
    st.caption("Beta: replies in this language may contain mistakes. Please ask a native speaker to check them.")
if lang["voice_note"]:
    st.caption(lang["voice_note"])

with st.sidebar:
    st.markdown("### 🌉 MindBridge")
    st.caption("Not a therapist. A bridge to real support.")
    api_key = get_api_key()
    if not api_key:
        # Sidebar fallback so the key is never hardcoded (handy for live demos)
        api_key = st.text_input("Groq API key", type="password",
                                help="Or set the GROQ_API_KEY environment variable.")
    restart_clicked = st.button("🔄 Start over", use_container_width=True)
    with st.expander("✉️ Test email settings"):
        st.caption("Checks the connection and login. Sends nothing.")
        if st.button("Run test", use_container_width=True):
            with st.spinner("Testing…"):
                for ok, line in test_email_settings():
                    (st.success if ok else st.error)(line)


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

messages = st.session_state.messages
user_turns = sum(1 for m in messages if m["role"] == "user")

# Progress: Talk -> Reflect -> Summarize -> Connect
stage = 3 if st.session_state.get("summary") else (2 if user_turns >= 2 else (1 if user_turns >= 1 else 0))
st.markdown(
    '<div class="mb-steps">' + "".join(
        f'<div class="mb-step {"done" if i < stage else ("active" if i == stage else "")}">{label}</div>'
        for i, label in enumerate(STEPS)) + "</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Show the conversation so far
# ---------------------------------------------------------------------------
for i, msg in enumerate(messages):
    with st.chat_message(msg["role"], avatar="🌉" if msg["role"] == "assistant" else "🙂"):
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

# Not sure where to start? One tap on a feeling begins the conversation
quick_text = None
if user_turns == 0:
    st.markdown('<p class="mb-hint">Not sure where to start? Tap how you feel:</p>', unsafe_allow_html=True)
    for row in (MOODS[:3], MOODS[3:]):
        for col, (emoji, word) in zip(st.columns(3), row):
            if col.button(f"{emoji} {word}", key=f"mood_{word}", use_container_width=True):
                quick_text = f"I'm feeling {word} today."


# ---------------------------------------------------------------------------
# Summarize button and the "keep your summary" card
# ---------------------------------------------------------------------------
location = ""
summarize_clicked = False
if user_turns >= 2:
    location = st.text_input("📍 Your city or country (optional, to find support near you)", key="location")
    summarize_clicked = st.button("📝 Summarize & show my next steps", type="primary", use_container_width=True)

saved_summary = st.session_state.get("summary")
if saved_summary:
    with st.container(border=True):
        st.markdown("#### 🌟 Keep your summary")
        st.download_button("⬇️ Download as a text file", data=summary_as_text(saved_summary),
                           file_name="mindbridge-summary.txt", mime="text/plain", use_container_width=True)
        with st.expander("📧 Email it to me"):
            if email_is_configured():
                to_address = st.text_input("Your email address").strip()
                own_address = st.checkbox("This is my own email address")
                st.caption("Your summary is private. Only send it to an inbox that only you can read.")
                if st.button("Send the summary", use_container_width=True):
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
                                send_summary_email(to_address, saved_summary, is_rtl)
                            st.session_state.emails_sent = sent + 1
                            st.success("Sent! Please check your inbox (and spam folder).")
                        except Exception as e:
                            if isinstance(e, smtplib.SMTPAuthenticationError):
                                st.error("The email account refused the login. For Gmail, use an "
                                         "app password (needs 2-step verification), not your normal password.")
                            elif isinstance(e, smtplib.SMTPServerDisconnected):
                                st.error("The email server closed the connection. Check SMTP_HOST and "
                                         "SMTP_PORT (Gmail: smtp.gmail.com, port 587 or 465), or try "
                                         "again later. You can still download the summary.")
                            else:
                                st.error(f"Couldn't send the email: {e}")
            else:
                st.caption("Emailing isn't set up on this app yet, but you can download the summary.")


# ---------------------------------------------------------------------------
# Get the user's input: tapped feeling, typed, or spoken
# ---------------------------------------------------------------------------
typed = st.chat_input(lang["placeholder"])
with st.expander("🎤 Speak instead of typing / بول کر بتائیں", expanded=user_turns < 2):
    recording = st.audio_input("Tap to record your message", key=f"mic_{st.session_state.mic_n}")

user_text = typed or quick_text
if recording is not None and not user_text:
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

st.markdown(f'<p class="mb-foot">{DISCLAIMER}</p>', unsafe_allow_html=True)
