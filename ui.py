"""
ui.py — Gradio interface for the Career Digital Twin.
Compatible with Gradio 6.x — uses gr.Blocks only, no gr.ChatInterface.
"""
 
import os
import shutil
import yaml
import gradio as gr
from pathlib import Path
from dotenv import load_dotenv
from ingest import ingest
from agent import run
 
load_dotenv()
 
def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
 
config = load_config()
DOCS_PATH = Path(config["docs_path"])
DOCS_PATH.mkdir(exist_ok=True)
DOCS_PASSWORD = os.getenv("DOCS_PASSWORD", "admin")
 
 
# ─── File conversion ──────────────────────────────────────────────────────────
 
def convert_to_md(src: Path) -> Path:
    suffix = src.suffix.lower()
    dest = DOCS_PATH / (src.stem + ".md")
    if suffix in (".md", ".txt"):
        shutil.copy(src, dest)
    elif suffix == ".pdf":
        import fitz
        doc = fitz.open(str(src))
        text = "\n\n".join(page.get_text() for page in doc)
        dest.write_text(text, encoding="utf-8")
    elif suffix == ".docx":
        from docx import Document
        doc = Document(str(src))
        text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        dest.write_text(text, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return dest
 
 
# ─── Chat logic ───────────────────────────────────────────────────────────────
 
def respond(message, history):
    if not message.strip():
        return history, ""
    agent_history = []
    for m in history:
        if isinstance(m, dict):
            agent_history.append({"role": m["role"], "content": m["content"]})
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            agent_history.append({"role": "user", "content": m[0]})
            if m[1]:
                agent_history.append({"role": "assistant", "content": m[1]})
    result = run(question=message, chat_history=agent_history)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": result["answer"]},
    ]
    return history, ""
 
 
# ─── Docs logic ───────────────────────────────────────────────────────────────
 
def get_doc_choices():
    return [f.name for f in sorted(DOCS_PATH.glob("*.md"))]
 
 
def upload_and_ingest(files, password):
    if password != DOCS_PASSWORD:
        return "❌ Wrong password.", gr.update()
    if not files:
        return "No files selected.", gr.update()
    saved, errors = [], []
    for file in files:
        try:
            dest = convert_to_md(Path(file.name))
            saved.append(dest.name)
        except Exception as e:
            errors.append(f"{Path(file.name).name}: {e}")
    try:
        chroma_path = Path(config["vectorstore"]["path"])
        if chroma_path.exists():
            shutil.rmtree(chroma_path)
        ingest()
        ingest_msg = f"✅ Ingested {len(get_doc_choices())} file(s)."
    except Exception as e:
        ingest_msg = f"❌ Ingestion failed: {e}"
    parts = []
    if saved:
        parts.append(f"✅ Uploaded: {', '.join(saved)}")
    if errors:
        parts.append(f"⚠️ Errors: {'; '.join(errors)}")
    parts.append(ingest_msg)
    return "\n".join(parts), gr.update(choices=get_doc_choices(), value=[])
 
 
def delete_selected(selected, password):
    if password != DOCS_PASSWORD:
        return "❌ Wrong password.", gr.update()
    if not selected:
        return "No files selected.", gr.update()
    deleted = []
    for name in selected:
        target = DOCS_PATH / name
        if target.exists():
            target.unlink()
            deleted.append(name)
    try:
        chroma_path = Path(config["vectorstore"]["path"])
        if chroma_path.exists():
            shutil.rmtree(chroma_path)
        remaining = get_doc_choices()
        if remaining:
            ingest()
            ingest_msg = f"✅ Re-ingested {len(remaining)} remaining file(s)."
        else:
            ingest_msg = "ℹ️ No documents left in knowledge base."
    except Exception as e:
        ingest_msg = f"❌ Ingestion failed: {e}"
    return f"🗑️ Deleted: {', '.join(deleted)}\n{ingest_msg}", gr.update(choices=get_doc_choices(), value=[])
 
 
# ─── UI ───────────────────────────────────────────────────────────────────────
 
EXAMPLES = [
    "What is your professional background?",
    "What projects have you built?",
    "What is your main tech stack?",
    "Are you open to remote work?",
    "What are your salary expectations?",
    "What are you most proud of professionally?",
]
 
with gr.Blocks(title="Career Digital Twin") as demo:
 
    gr.Markdown("# Career Digital Twin 🤖")
    gr.Markdown("*An AI agent representing a candidate — grounded exclusively in their documents.*")
 
    with gr.Tabs():
 
        # ── Tab 1: Chat ───────────────────────────────────────────────────────
        with gr.Tab("💬 Chat"):
            chatbot = gr.Chatbot(
                value=[{"role": "assistant", "content": "Hello! Ask me anything about the candidate's background, projects, skills, or availability."}],
                height=460,
                placeholder="Ask me about my experience, projects, skills, or availability...",
            )
            with gr.Row():
                msg_box = gr.Textbox(
                    placeholder="Type your question here...",
                    label="",
                    scale=5,
                    lines=1,
                )
                send_btn = gr.Button("Send ➤", variant="primary", scale=1)
 
            gr.Examples(
                examples=EXAMPLES,
                inputs=msg_box,
                label="Example questions",
            )
 
            send_btn.click(respond, inputs=[msg_box, chatbot], outputs=[chatbot, msg_box])
            msg_box.submit(respond, inputs=[msg_box, chatbot], outputs=[chatbot, msg_box])
 
        # ── Tab 2: Documents ──────────────────────────────────────────────────
        with gr.Tab("📂 Manage Documents"):
            gr.Markdown("### Knowledge base management\nThis tab is protected. Enter the password to manage documents.")

            password_input = gr.Textbox(
                label="🔒 Password",
                type="password",
                placeholder="Enter password to access document management",
            )
            unlock_btn = gr.Button("Unlock", variant="primary")
            auth_status = gr.Textbox(label="", interactive=False, visible=True)

            with gr.Column(visible=False) as docs_panel:
                gr.Markdown("Supported: **PDF**, **Word (.docx)**, **Markdown (.md)**, **Text (.txt)** — auto-converted and ingested on upload.")
                gr.Markdown("---")
                with gr.Row():
                    with gr.Column(scale=3):
                        gr.Markdown("#### Upload new documents")
                        upload = gr.File(
                            label="Drag & drop or click to upload",
                            file_types=[".md", ".pdf", ".docx", ".txt"],
                            file_count="multiple",
                            height=150,
                        )
                        upload_btn = gr.Button("⬆️ Upload & Ingest", variant="primary")
                        upload_status = gr.Textbox(label="Status", interactive=False, lines=3)

                    with gr.Column(scale=2):
                        gr.Markdown("#### Current documents")
                        file_selector = gr.CheckboxGroup(
                            choices=get_doc_choices(),
                            value=[],
                            label="",
                            info="Check files to select for deletion",
                        )
                        delete_btn = gr.Button("🗑️ Delete selected", variant="stop")
                        delete_status = gr.Textbox(label="", interactive=False, lines=2)

            def check_password(pwd):
                if pwd == DOCS_PASSWORD:
                    return gr.update(visible=True), "✅ Access granted.", gr.update(choices=get_doc_choices(), value=[])
                return gr.update(visible=False), "❌ Wrong password.", gr.update()

            unlock_btn.click(
                fn=check_password,
                inputs=[password_input],
                outputs=[docs_panel, auth_status, file_selector],
            )
            password_input.submit(
                fn=check_password,
                inputs=[password_input],
                outputs=[docs_panel, auth_status, file_selector],
            )
            upload_btn.click(
                fn=upload_and_ingest,
                inputs=[upload, password_input],
                outputs=[upload_status, file_selector],
            )
            delete_btn.click(
                fn=delete_selected,
                inputs=[file_selector, password_input],
                outputs=[delete_status, file_selector],
            )
 
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)