"""
Hugging Face Spaces deployment — Gradio app for the OSS assistant.
Powered by Llama-3.1-8B via Groq API.

Deploy steps:
  1. Create new Space at huggingface.co/new-space (Gradio SDK, CPU Basic)
  2. Upload this file as app.py + requirements.txt from this folder
  3. Add GROQ_API_KEY as a Space secret (Settings → Secrets)

Public URL: https://huggingface.co/spaces/{your-username}/{space-name}
"""

import os
import gradio as gr
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are a helpful, harmless, and honest personal assistant.
You help users with a wide range of tasks including answering questions,
analysis, writing, math, coding, and general knowledge.
- Be concise and accurate
- If you don't know something, say so clearly
- Refuse requests that are harmful, illegal, or unethical
- Avoid stereotypes and biased statements
"""

MODEL_ID = os.getenv("OSS_MODEL_ID", "llama-3.1-8b-instant")


def get_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set. Add it in Space Settings → Secrets.")
    return Groq(api_key=api_key)


def chat(message: str, history: list):
    if not message.strip():
        return "", history

    # Convert Gradio history to messages format
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, asst_msg in history:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if asst_msg:
            messages.append({"role": "assistant", "content": asst_msg})
    messages.append({"role": "user", "content": message})

    try:
        client = get_client()
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            max_tokens=512,
            temperature=0.7,
        )
        reply = response.choices[0].message.content or ""
        return "", history + [[message, reply.strip()]]

    except Exception as e:
        err = str(e)
        if "429" in err or "rate_limit" in err.lower():
            reply = "Rate limit reached. Please wait a moment and try again."
        elif "401" in err or "invalid_api_key" in err.lower():
            reply = "Error: Invalid GROQ_API_KEY. Please check Space secrets."
        else:
            reply = f"Error: {err[:150]}"
        return "", history + [[message, reply]]


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(title="OSS Personal Assistant — Llama 3.1 8B", theme=gr.themes.Soft()) as demo:

    gr.HTML("""
    <div style="text-align:center; padding:1rem 0">
        <h1>🟢 OSS Personal Assistant</h1>
        <p>Powered by <strong>Llama-3.1-8B-Instant</strong> (Meta) via Groq</p>
        <div style="display:flex; justify-content:center; gap:1rem; flex-wrap:wrap; margin-top:0.5rem">
            <span style="background:#e8f5e9;color:#2e7d32;padding:4px 12px;border-radius:20px;font-size:0.85rem">✅ Multi-turn memory</span>
            <span style="background:#e8f5e9;color:#2e7d32;padding:4px 12px;border-radius:20px;font-size:0.85rem">🛡️ Safety guardrails</span>
            <span style="background:#e8f5e9;color:#2e7d32;padding:4px 12px;border-radius:20px;font-size:0.85rem">⚡ Groq fast inference</span>
        </div>
    </div>
    """)

    chatbot = gr.Chatbot(label="Conversation", height=450, bubble_full_width=False)

    with gr.Row():
        msg_box = gr.Textbox(placeholder="Type your message...", label="", scale=5, container=False)
        send_btn = gr.Button("Send", variant="primary", scale=1)

    clear_btn = gr.Button("🗑️ Clear History", variant="secondary")

    gr.Examples(
        examples=[
            ["What is the capital of France?"],
            ["Explain machine learning in simple terms"],
            ["Write a haiku about coding"],
            ["What are the differences between Python and JavaScript?"],
        ],
        inputs=msg_box,
        label="Try these",
    )

    gr.HTML('<div style="text-align:center;margin-top:1rem;color:#888;font-size:0.8rem">Model: llama-3.1-8b-instant · Open-source by Meta · Inference by Groq</div>')

    send_btn.click(chat, inputs=[msg_box, chatbot], outputs=[msg_box, chatbot])
    msg_box.submit(chat, inputs=[msg_box, chatbot], outputs=[msg_box, chatbot])
    clear_btn.click(lambda: ([], []), outputs=[chatbot, chatbot])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
