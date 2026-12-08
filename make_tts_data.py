"""Generate AI speech clips into data/fake (needs internet and: pip install gTTS)."""
import time

from gtts import gTTS

from config import FAKE_DIR

SENTENCES = [
    "The weather today is pleasant and the sky is clear.",
    "Please send me the report before the meeting starts.",
    "I am learning how artificial intelligence can recognise voices.",
    "The train to Mangaluru leaves at six in the evening.",
    "Could you tell me how to get to the nearest hospital?",
    "My favourite subject is computer science because it is creative.",
    "Remember to submit the project before the deadline on Friday.",
    "The market was crowded with people buying fresh vegetables.",
    "He opened the window and listened to the rain falling outside.",
    "Technology is changing the way we communicate every day.",
]
ACCENTS = ["com", "co.in", "co.uk", "com.au", "ca", "ie"]


def main():
    FAKE_DIR.mkdir(parents=True, exist_ok=True)
    for tld in ACCENTS:
        for i, text in enumerate(SENTENCES):
            out = FAKE_DIR / f"tts_{tld.replace('.', '_')}_{i:02d}.mp3"
            if out.exists():
                continue
            gTTS(text=text, lang="en", tld=tld).save(str(out))
            time.sleep(0.5)
    print("Done. Check data/fake")


if __name__ == "__main__":
    main()
