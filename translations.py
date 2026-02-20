import os
import sys
from typing import List
from transformers import pipeline
from docx import Document
from langdetect import detect
from PyPDF2 import PdfReader
from tqdm import tqdm

def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)

def read_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def load_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf": return read_pdf(path)
    if ext == ".docx": return read_docx(path)
    if ext == ".txt": return read_txt(path)
    raise ValueError("Formato não suportado (use PDF, DOCX ou TXT)")

def save_docx(path: str, text: str):
    doc = Document()
    for para in text.split("\n"):
        doc.add_paragraph(para)
    doc.save(path)

def chunk_text(text: str, max_chars: int = 1500) -> List[str]:
    parts, chunks, cur = text.split("\n"), [], ""
    for p in parts:
        if len(cur) + len(p) + 1 <= max_chars:
            cur += p + "\n"
        else:
            if cur.strip(): chunks.append(cur)
            cur = p + "\n"
    if cur.strip(): chunks.append(cur)
    return chunks

def translate_text(text: str, src_hint: str = None, tgt: str = "pt-BR") -> str:
    if not src_hint:
        src_hint = detect(text[:5000])
    src = src_hint.split("-")[0]
    tgt_norm = tgt.split("-")[0]
    model_name = f"Helsinki-NLP/opus-mt-{src}-{tgt_norm}"
    translator = pipeline("translation", model=model_name)
    out = []
    for ch in tqdm(chunk_text(text, 1500), desc=f"Traduzindo {src}->{tgt_norm}"):
        if ch.strip():
            res = translator(ch)
            if isinstance(res, list) and res and "translation_text" in res[0]:
                out.append(res[0]["translation_text"])
            else:
                out.append(str(res))
        else:
            out.append(ch)
    return "\n".join(out)

def main():
    if len(sys.argv) < 2:
        print('Uso: python tradutor.py "CAMINHO_DO_ARQUIVO.pdf|.docx|.txt"')
        sys.exit(1)

    caminho = " ".join(sys.argv[1:]).strip().strip('"')
    if not os.path.exists(caminho):
        print("Caminho não encontrado. Verifique o caminho e use aspas se houver espaços.")
        sys.exit(1)

    print("Lendo arquivo...")
    texto = load_text(caminho)
    if not texto.strip():
        print("Não foi possível extrair texto (PDF pode ser escaneado). Faça OCR antes.")
        sys.exit(1)

    print("Traduzindo para pt-BR (na 1ª vez pode demorar para baixar o modelo)...")
    traduzido = translate_text(texto, tgt="pt-BR")

    saida = os.path.splitext(caminho)[0] + "_traduzido.docx"
    save_docx(saida, traduzido)
    print(f"✔ Arquivo traduzido salvo em: {saida}")

if __name__ == "__main__":
    main()