import os
import argparse
from typing import List, Optional, Dict, Any
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
)
from rag_pipeline import RAGPipeline
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
)
import os
import argparse
from typing import List, Optional, Dict, Any
from pathlib import Path

def get_loader(file_path: str):
    """Get appropriate document loader based on file extension"""
    file_ext = os.path.splitext(file_path)[1].lower()
    
    if file_ext == '.pdf':
        return PyPDFLoader(file_path)
    elif file_ext == '.txt':
        return TextLoader(file_path)
    elif file_ext in ['.docx', '.doc']:
        return Docx2txtLoader(file_path)
    elif file_ext == '.md':
        return UnstructuredMarkdownLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_ext}")

def load_documents(file_paths: List[str]) -> List[Dict[str, Any]]:
    """Load documents from multiple files"""
    documents = []
    
    for file_path in file_paths:
        try:
            loader = get_loader(file_path)
            docs = loader.load()
            
            # Add file metadata to each document
            for doc in docs:
                doc.metadata['source'] = file_path
            
            documents.extend(docs)
            print(f"Loaded {len(docs)} documents from {file_path}")
            
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
    
    return documents

def chunk_documents(documents: List[Dict[str, Any]], 
                   chunk_size: int = 1000, 
                   chunk_overlap: int = 200) -> List[Dict[str, Any]]:
    """Split documents into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    
    chunks = []
    for doc in documents:
        chunks.extend(text_splitter.split_documents([doc]))
    
    return chunks

def main():
    parser = argparse.ArgumentParser(description='Ingest documents into the RAG system')
    parser.add_argument('files', nargs='+', help='Files to process (PDF, TXT, DOCX, MD)')
    parser.add_argument('--index-dir', default='./index', help='Directory to store the FAISS index')
    parser.add_argument('--chunk-size', type=int, default=1000, help='Chunk size for text splitting')
    parser.add_argument('--chunk-overlap', type=int, default=200, help='Chunk overlap for text splitting')
    parser.add_argument('--llm-provider', default='openai', help='LLM provider (openai, huggingface, ollama)')
    parser.add_argument('--openai-api-key', help='OpenAI API key')
    
    args = parser.parse_args()
    
    # Set environment variables
    if args.openai_api_key:
        os.environ['OPENAI_API_KEY'] = args.openai_api_key
    
    # Check if files exist
    for file_path in args.files:
        if not os.path.exists(file_path):
            print(f"Error: File not found: {file_path}")
            return
    
    # Load and process documents
    print(f"Loading {len(args.files)} files...")
    documents = load_documents(args.files)
    
    if not documents:
        print("No valid documents found to process.")
        return
    
    print(f"Splitting {len(documents)} documents into chunks...")
    chunks = chunk_documents(
        documents, 
        chunk_size=args.chunk_size, 
        chunk_overlap=args.chunk_overlap
    )
    
    print(f"Created {len(chunks)} chunks. Creating/updating index...")
    
    # Initialize RAG pipeline
    rag = RAGPipeline(
        index_dir=args.index_dir,
        llm_provider=args.llm_provider,
        openai_api_key=args.openai_api_key
    )
    
    # Add documents to the vector store
    texts = [doc.page_content for doc in chunks]
    metadatas = [doc.metadata for doc in chunks]
    
    # Add documents in batches to avoid memory issues
    batch_size = 10
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        batch_metadatas = metadatas[i:i + batch_size]
        rag.add_documents(batch_texts, batch_metadatas)
        print(f"Processed batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
    
    print(f"Successfully indexed {len(chunks)} chunks in {args.index_dir}")

if __name__ == "__main__":
    main()
