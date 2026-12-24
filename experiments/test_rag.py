from rag_langchain_new import load_pdf, build_vector_store, ask_rag

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python test_rag.py <path-to-medical.pdf>")
        raise SystemExit(1)

    pdf_path = sys.argv[1]
    text = load_pdf(pdf_path)
    build_vector_store(text, pdf_path)
    print(ask_rag("What are the key topics covered in this document?"))
