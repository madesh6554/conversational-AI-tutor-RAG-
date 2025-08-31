import os
from typing import List, Optional, Dict, Any
from langchain.chains import RetrievalQA
from langchain.vectorstores import Chroma
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.llms.base import LLM
from langchain.llms import OpenAI, HuggingFaceHub

# Add Ollama support
try:
    from langchain.llms import Ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

class RAGPipeline:
    def __init__(self, index_dir: str, llm_provider: str = "openai", openai_api_key: Optional[str] = None):
        self.index_dir = index_dir
        self.llm_provider = llm_provider.lower()
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")

        # Initialize embeddings
        self.embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Load or create vector store
        self.vectorstore = self._load_or_create_vectorstore()

        # Initialize LLM
        self.llm = self._init_llm()

        # Initialize QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(),
            return_source_documents=True
        )

    def _load_or_create_vectorstore(self):
        # Check if index exists
        if os.path.exists(self.index_dir) and os.listdir(self.index_dir):
            return Chroma(
                persist_directory=self.index_dir,
                embedding_function=self.embeddings
            )
        else:
            # Create empty Chroma index if it doesn't exist
            os.makedirs(self.index_dir, exist_ok=True)
            return Chroma.from_texts(
                ["Initial document"], 
                self.embeddings,
                persist_directory=self.index_dir
            )

    def _init_llm(self) -> LLM:
        if self.llm_provider == "openai":
            if not self.openai_api_key:
                raise ValueError("OPENAI_API_KEY is required for OpenAI provider")
            return OpenAI(
                openai_api_key=self.openai_api_key, 
                model_name="gpt-4-1106-preview"  # or another available model
            )
            
        elif self.llm_provider == "huggingface":
            hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
            if not hf_token:
                raise ValueError("HUGGINGFACEHUB_API_TOKEN is required for HuggingFace provider")
            return HuggingFaceHub(
                repo_id="google/flan-t5-xxl",
                model_kwargs={"temperature": 0.7, "max_length": 512}
            )
            
        elif self.llm_provider == "ollama":
            if not OLLAMA_AVAILABLE:
                raise ImportError("Ollama is not installed. Install with: pip install ollama")
            return Ollama(model="llama2")  # or another model you have pulled
            
        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")

    def query(self, query_text: str) -> Dict[str, Any]:
        """Query the RAG pipeline and return response with sources."""
        result = self.qa_chain({"query": query_text})
        
        # Extract sources from source documents
        sources = []
        if hasattr(result, 'source_documents'):
            sources = [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": doc.metadata.get("score", 0.0)
                }
                for doc in result.source_documents
            ]
        
        # Determine emotion based on query and response
        emotion = self._determine_emotion(query_text, result["result"])
        
        return {
            "text": result["result"],
            "emotion": emotion,
            "sources": sources
        }

    def chat(self, messages: List[Dict]) -> Dict[str, Any]:
        """Handle multi-turn conversation."""
        # For multi-turn chat, use the last user message as the query
        # and include conversation history in the context
        if not messages:
            return {"text": "I didn't catch that. Could you please repeat?", "emotion": "neutral", "sources": []}
            
        last_message = messages[-1]["content"]
        return self.query(last_message)
    
    def _determine_emotion(self, query: str, response: str) -> str:
        """
        Determine emotion based on query and response using a combination of
        keyword matching and sentiment analysis.
        
        Returns:
            str: One of 'happy', 'thinking', 'explaining', or 'neutral'
        """
        query = query.lower()
        response = response.lower()
        
        # Check for question marks in the response (indicating the AI is asking a question)
        if '?' in response:
            return "thinking"
            
        # Check for explanation indicators
        explanation_indicators = [
            'because', 'since', 'as', 'explain', 'reason', 'due to', 
            'therefore', 'thus', 'hence', 'as a result', 'which means'
        ]
        if any(indicator in response for indicator in explanation_indicators):
            return "explaining"
            
        # Check for thinking/uncertainty indicators
        thinking_indicators = [
            'i think', 'i believe', 'maybe', 'perhaps', 'possibly',
            'might be', 'could be', 'not sure', 'uncertain', 'consider',
            'on the other hand', 'however', 'but', 'although'
        ]
        if any(indicator in response for indicator in thinking_indicators):
            return "thinking"
            
        # Check for positive sentiment indicators
        positive_words = [
            'great', 'wonderful', 'awesome', 'excellent', 'amazing',
            'perfect', 'good', 'nice', 'happy', 'pleased', 'delighted',
            'fantastic', 'superb', 'outstanding', 'brilliant', 'fabulous'
        ]
        if any(word in response for word in positive_words):
            return "happy"
            
        # Check for negative sentiment indicators
        negative_words = [
            'sorry', 'unfortunately', 'apologize', 'regret', 'sad',
            'unhappy', 'disappointed', 'problem', 'issue', 'error',
            'cannot', 'can\'t', 'won\'t', 'shouldn\'t', 'couldn\'t',
            'wouldn\'t', 'didn\'t', 'doesn\'t', 'isn\'t', 'aren\'t'
        ]
        if any(word in response for word in negative_words):
            return "thinking"  # Default to thinking for negative responses
            
        # Check for list-like responses
        if any(sep in response for sep in [':', '- ', '•', '1.', '2.', '3.']):
            return "explaining"
            
        # Check for short responses (more likely to be neutral)
        if len(response.split()) < 5:
            return "neutral"
            
        # Default to neutral if no other indicators match
        return "neutral"

    def add_documents(self, documents: List[str], metadatas: Optional[List[Dict]] = None):
        """Add documents to the vector store."""
        if metadatas and len(metadatas) != len(documents):
            raise ValueError("metadatas must be the same length as documents")
            
        if not metadatas:
            metadatas = [{}] * len(documents)
            
        # Add documents to vector store and persist
        self.vectorstore.add_texts(
            texts=documents,
            metadatas=metadatas or [{}] * len(documents)
        )
        self.vectorstore.persist()
