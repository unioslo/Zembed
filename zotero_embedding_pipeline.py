#!/usr/bin/env python3
import os
import sys
import json
import time
import datetime
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Iterator, Tuple
import logging

import requests
from pyzotero import zotero
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

class ZoteroEmbeddingPipeline:
    """Main pipeline class for Zotero PDF processing and embedding."""
    
    def __init__(self):
        self.api_key = os.environ.get('ZOTERO_API_KEY')
        self.library_type = os.environ.get('ZOTERO_LIBRARY_TYPE', 'user')
        self.library_id = os.environ.get('ZOTERO_LIBRARY_ID')
        self.storage_dir = Path(os.environ.get('STORAGE_DIR', './storage'))
        self.gguf_model_url = os.environ.get('GGUF_MODEL_URL', '')
        
        # Validate required environment
        if not self.api_key:
            raise ValueError("ZOTERO_API_KEY environment variable required")
        if not self.library_id:
            raise ValueError("ZOTERO_LIBRARY_ID environment variable required")
        
        # Setup directories
        self.pdf_dir = self.storage_dir / 'pdfs'
        self.chroma_dir = self.storage_dir / 'chroma_db'
        self.models_dir = self.storage_dir / 'models'
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize Zotero client
        self.zot = zotero.Zotero(self.library_id, self.library_type, self.api_key)
        
        # Initialize embedding model
        self.embedding_client = None
        self.use_llamacpp = False
        self.gguf_model_path = None
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="zotero_pdfs",
            metadata={"description": "Zotero PDF embeddings"}
        )
        
        logger.info(f"Pipeline initialized:")
        logger.info(f"  Library: {self.library_type}/{self.library_id}")
        logger.info(f"  Storage: {self.storage_dir}")
        logger.info(f"  GGUF Model URL: {self.gguf_model_url if self.gguf_model_url else 'None (will use SentenceTransformers)'}")
    
    def _download_gguf_model(self) -> Optional[Path]:
        """Download GGUF model from URL if provided."""
        if not self.gguf_model_url:
            return None
        
        # Generate filename from URL hash to avoid redownloading
        url_hash = hashlib.md5(self.gguf_model_url.encode()).hexdigest()[:8]
        filename = self.gguf_model_url.split('/')[-1]
        if not filename.endswith('.gguf'):
            filename = f"model_{url_hash}.gguf"
        
        model_path = self.models_dir / filename
        
        # Skip if already downloaded
        if model_path.exists():
            logger.info(f"GGUF model already exists: {model_path.name}")
            return model_path
        
        try:
            logger.info(f"Downloading GGUF model from: {self.gguf_model_url}")
            response = requests.get(self.gguf_model_url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(model_path, 'wb') as f:
                if total_size:
                    with tqdm(total=total_size, unit='B', unit_scale=True, desc='Downloading GGUF') as pbar:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                                pbar.update(len(chunk))
                else:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            
            logger.info(f"GGUF model downloaded: {model_path.name} ({model_path.stat().st_size / (1024*1024):.1f} MB)")
            return model_path
            
        except Exception as e:
            logger.error(f"Failed to download GGUF model: {e}")
            if model_path.exists():
                model_path.unlink()  # Remove partial download
            return None
    
    def _init_embedding_model(self):
        if self.embedding_client is not None:
            return
        
        # Try llama-cpp-python with GGUF model if URL provided
        if self.gguf_model_url:
            try:
                self.gguf_model_path = self._download_gguf_model()
                if self.gguf_model_path:
                    logger.info(f"Initializing llama.cpp with GGUF model: {self.gguf_model_path.name}")
                    self.embedding_client = Llama(
                        model_path=str(self.gguf_model_path),
                        embedding=True,
                        n_ctx=2048,
                        n_batch=512,
                        verbose=False
                    )
                    self.use_llamacpp = True
                    logger.info(f"Using llama-cpp-python with GGUF model: {self.gguf_model_path.name}")
                    return
            except Exception as e:
                logger.warning(f"llama-cpp-python initialization failed: {e}")
        
        # fix (not yet working)
        # try:
        #     default_model = 'sentence-transformers/all-MiniLM-L6-v2'
        #     self.embedding_client = SentenceTransformer(default_model)
        #     self.use_llamacpp = False
        #     logger.info(f"Using SentenceTransformers model: {default_model}")
        # except Exception as e:
        #     raise RuntimeError(f"Could not initialize any embedding model: {e}")
    
    def get_pdf_attachments(self, limit: int = 100) -> List[Dict]:
        logger.info(f"Fetching items from Zotero (limit: {limit})")
        
        # Get all items
        items = self.zot.items(limit=limit)
        
        pdf_attachments = []
        for item in items:
            data = item.get('data', {})
            
            # Check if this is a PDF attachment
            if (data.get('itemType') == 'attachment' and 
                data.get('contentType') == 'application/pdf'):
                
                pdf_info = {
                    'key': item['key'],
                    'title': data.get('title', item['key']),
                    'filename': data.get('filename', ''),
                    'parent_key': data.get('parentItem', ''),
                    'date_added': data.get('dateAdded', ''),
                    'tags': [tag['tag'] for tag in data.get('tags', [])]
                }
                pdf_attachments.append(pdf_info)
        
        logger.info(f"Found {len(pdf_attachments)} PDF attachments")
        return pdf_attachments
    
    def download_pdf(self, pdf_info: Dict) -> Optional[Path]:
        """Download a single PDF from Zotero."""
        key = pdf_info['key']
        title = pdf_info['title']
        
        # Generate safe filename
        safe_title = "".join(c for c in title[:50] if c.isalnum() or c in (' ', '-', '_')).strip()
        if not safe_title:
            safe_title = key
        
        pdf_path = self.pdf_dir / f"{key}_{safe_title}.pdf"
        
        # Skip if already exists
        if pdf_path.exists():
            logger.debug(f"PDF already exists: {pdf_path.name}")
            return pdf_path
        
        try:
            # Download PDF file from Zotero
            logger.info(f"Downloading: {title[:60]}")
            pdf_data = self.zot.file(key)
            
            with open(pdf_path, 'wb') as f:
                f.write(pdf_data)
            
            logger.debug(f"Downloaded: {pdf_path.name} ({len(pdf_data)} bytes)")
            return pdf_path
            
        except Exception as e:
            logger.error(f"Failed to download {key} ({title}): {e}")
            return None
    
    def extract_pdf_text(self, pdf_path: Path) -> Iterator[Tuple[int, str]]:
        """Extract text from PDF pages."""
        try:
            reader = PdfReader(str(pdf_path))
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text() or ''
                if text.strip():
                    yield page_num, text.strip()
        except Exception as e:
            logger.error(f"Failed to extract text from {pdf_path.name}: {e}")
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        self._init_embedding_model()
        
        if self.use_llamacpp:
            embeddings = []
            for text in texts:
                try:
                    # Truncate text to avoid context length issues
                    truncated = text[:2000]
                    embedding = self.embedding_client.embed(truncated)
                    embeddings.append(embedding)
                except Exception as e:
                    logger.error(f"llama-cpp-python embedding failed: {e}")
                    # Fallback: use a zero vector with appropriate dimension
                    embeddings.append([0.0] * 384)  # Common embedding dimension
            return embeddings
        # else:
        #     truncated_texts = [text[:5000] for text in texts]  # Truncate
        #     embeddings = self.embedding_client.encode(
        #         truncated_texts, 
        #         convert_to_numpy=True,
        #         show_progress_bar=False
        #     )
        #     return embeddings.tolist()
    
    def process_pdf_to_embeddings(self, pdf_path: Path, pdf_info: Dict) -> int:
        doc_count = 0
        batch_size = 32
        
        # Collect text pages
        pages = list(self.extract_pdf_text(pdf_path))
        if not pages:
            logger.warning(f"No text extracted from {pdf_path.name}")
            return 0
        
        logger.info(f"Processing {len(pages)} pages from {pdf_path.name}")
        
        # Process in batches
        for i in range(0, len(pages), batch_size):
            batch_pages = pages[i:i + batch_size]
            
            batch_ids = []
            batch_texts = []
            batch_metadatas = []
            
            for page_num, text in batch_pages:
                doc_id = f"{pdf_info['key']}_p{page_num}"
                batch_ids.append(doc_id)
                batch_texts.append(text[:5000])  # Truncate very long pages
                batch_metadatas.append({
                    'zotero_key': pdf_info['key'],
                    'page': page_num,
                    'title': pdf_info['title'],
                    'filename': pdf_info.get('filename', ''),
                    'parent_key': pdf_info.get('parent_key', ''),
                    'date_added': pdf_info.get('date_added', ''),
                    'tags': ','.join(pdf_info.get('tags', []))
                })
            
            # Generate embeddings
            try:
                embeddings = self.generate_embeddings(batch_texts)
                
                # Store in ChromaDB
                self.collection.add(
                    ids=batch_ids,
                    documents=batch_texts,
                    metadatas=batch_metadatas,
                    embeddings=embeddings
                )
                
                doc_count += len(batch_ids)
                logger.debug(f"Stored batch: {len(batch_ids)} pages")
                
            except Exception as e:
                logger.error(f"Failed to process batch for {pdf_path.name}: {e}")
        
        return doc_count
    
    def run_pipeline(self, max_pdfs: Optional[int] = None, limit: int = 100):
        logger.info("Starting Zotero embedding pipeline")
        start_time = time.time()
        
        # 1. Get PDF attachments
        pdf_attachments = self.get_pdf_attachments(limit=limit)
        
        if max_pdfs:
            pdf_attachments = pdf_attachments[:max_pdfs]
            logger.info(f"Limited to first {max_pdfs} PDFs")
        
        if not pdf_attachments:
            logger.warning("No PDF attachments found")
            return
        
        # 2. Download PDFs
        logger.info("Downloading PDFs...")
        downloaded_pdfs = []
        
        for pdf_info in tqdm(pdf_attachments, desc="Downloading"):
            pdf_path = self.download_pdf(pdf_info)
            if pdf_path:
                downloaded_pdfs.append((pdf_path, pdf_info))
        
        logger.info(f"Downloaded {len(downloaded_pdfs)} PDFs")
        
        # 3. Process PDFs to embeddings
        logger.info("Generating embeddings and storing in ChromaDB...")
        total_docs = 0
        
        for pdf_path, pdf_info in tqdm(downloaded_pdfs, desc="Embedding"):
            doc_count = self.process_pdf_to_embeddings(pdf_path, pdf_info)
            total_docs += doc_count
        
        # 4. Summary
        elapsed = time.time() - start_time
        logger.info("Pipeline completed!")
        logger.info(f"  PDFs processed: {len(downloaded_pdfs)}")
        logger.info(f"  Documents stored: {total_docs}")
        logger.info(f"  ChromaDB location: {self.chroma_dir}")
        logger.info(f"  Runtime: {elapsed:.1f} seconds")
        
        summary = {
            'completed_at': datetime.datetime.now().isoformat(),
            'pdfs_processed': len(downloaded_pdfs),
            'documents_stored': total_docs,
            'runtime_seconds': elapsed,
            'embedding_model': str(self.gguf_model_path.name) if self.gguf_model_path else 'SentenceTransformers',
            'gguf_model_url': self.gguf_model_url if self.gguf_model_url else None,
            'library': f"{self.library_type}/{self.library_id}"
        }
        
        summary_path = self.storage_dir / 'pipeline_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Summary saved to: {summary_path}")

def main():
    try:
        max_pdfs = None
        limit = 100
        
        if len(sys.argv) > 1:
            max_pdfs = int(sys.argv[1])
        if len(sys.argv) > 2:
            limit = int(sys.argv[2])
        
        # Run pipeline
        pipeline = ZoteroEmbeddingPipeline()
        pipeline.run_pipeline(max_pdfs=max_pdfs, limit=limit)
        
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()