import os
import io
import edge_tts
from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAI

app = FastAPI()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "ВСТАВЬТЕ_СЮДА_ВАШ_КЛЮЧ_GSK")

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

@app.get("/")
def health_check():
    return {"status": "ok", "message": "English Trainer API is running"}

@app.get("/generate-question")
async def generate_question(level: str = "B1", topic: str = "general"):
    try:
        prompt = f"""
        Generate ONE engaging, natural conversational question in English for a student at CEFR level {level}.
        Topic: {topic}.
        
        Rules:
        - Output ONLY the question text itself.
        - No quotes, no introductory phrases (like "Here is a question:"), no translations, and no extra comments.
        - Make it open-ended so the student has to give a detailed answer (2-4 sentences).
        """

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8
        )

        question = response.choices[0].message.content.strip().strip('"')
        return {"question": question}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/tts")
async def text_to_speech(text: str, voice: str = "en-US-JennyNeural"):
    try:
        communicate = edge_tts.Communicate(text, voice)
        audio_stream = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_stream.write(chunk["data"])
        audio_stream.seek(0)
        return StreamingResponse(audio_stream, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze")
async def analyze_speech(question: str = Form(...), audio: UploadFile = ...):
    try:
        audio_bytes = await audio.read()
        
        transcription = client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=(audio.filename or "audio.wav", audio_bytes),
            language="en"
        )
        user_text = transcription.text.strip()

        if not user_text:
            return {
                "recognized_text": "(Тишина или неразборчивая речь)",
                "feedback": "Не удалось распознать слова. Попробуйте записать ответ еще раз, говоря чуть громче."
            }

        prompt = f"""
        Ты дружелюбный и опытный преподаватель английского языка.
        Пользователю задали вопрос: "{question}"
        Он ответил голосом (текст распознан автоматически): "{user_text}"

        Твоя задача — дать полезный разбор на русском языке (используй Markdown):
        1. **Оценка и ошибки:** Если есть грамматические, лексические ошибки или несоответствие вопросу — мягко укажи на них и объясни правило. Если ошибок нет — похвали! (Не придирайся к знакам препинания и заглавным буквам, так как это расшифровка голоса).
        2. **Как сказать лучше:** Напиши 1-2 варианта, как эту же мысль выразил бы носитель языка более естественно.
        """

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5
        )

        return {
            "recognized_text": user_text,
            "feedback": response.choices[0].message.content
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
