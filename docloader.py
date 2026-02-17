from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    DirectoryLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_split_docs(root_folder: str):
    """
    Recursively load all PDFs, DOCXs, TXTs with metadata (filename, page),
    then split them into chunks for vector embeddings.
    
    Returns:
        List[Document]: List of split Document objects ready for embedding.
    """
    docs = []
    root = Path(root_folder)

    for path in root.rglob("*"):
        try:

            if path.name.startswith("~$"):
                    continue
            if path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(path))
                for i, doc in enumerate(loader.load()):
                    doc.metadata["source"] = path.name
                    doc.metadata["page"] = i + 1
                    docs.append(doc)
            elif path.suffix.lower() == ".docx":
                loader = UnstructuredWordDocumentLoader(str(path))
                for doc in loader.load():
                    doc.metadata["source"] = path.name
                    doc.metadata["page"] = 1
                    docs.append(doc)
            elif path.suffix.lower() in [".txt", ".md"]:
                loader = TextLoader(str(path), encoding="utf-8")
                for doc in loader.load():
                    doc.metadata["source"] = path.name
                    doc.metadata["page"] = 1
                    docs.append(doc)
        except Exception as e:
            print(f"Error loading {path}: {e}")
        
    # Split into chunks for embedding
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    return chunks
