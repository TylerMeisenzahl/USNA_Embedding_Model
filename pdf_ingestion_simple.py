"""
Simple PDF Ingestion Module - Minimal version for testing
"""
import fitz  # PyMuPDF
from pathlib import Path
from typing import Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimplePDFProcessor:
    """
    A simple, robust PDF processor for testing purposes.
    """
    
    def __init__(self):
        """Initialize the simple PDF processor."""
        logger.info("SimplePDFProcessor initialized.")
    
    def extract_text_from_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract text from a PDF file using PyMuPDF.
        
        Args:
            pdf_path (Path): Path to the PDF file
            
        Returns:
            Dict[str, Any]: Extracted text and metadata
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            logger.error(f"PDF file not found: {pdf_path}")
            return {}
        
        if not pdf_path.suffix.lower() == '.pdf':
            logger.error(f"File is not a PDF: {pdf_path}")
            return {}
        
        try:
            logger.info(f"Opening PDF: {pdf_path.name}")
            
            # Open PDF document
            doc = fitz.open(str(pdf_path))
            
            # Get basic info immediately
            page_count = doc.page_count
            logger.info(f"PDF has {page_count} pages")
            
            # Initialize result
            result = {
                "full_text": "",
                "page_texts": [],
                "metadata": {
                    "file_name": pdf_path.name,
                    "total_pages": page_count,
                    "file_size": pdf_path.stat().st_size
                },
                "total_characters": 0,
                "total_words": 0
            }
            
            # Extract text from each page
            for page_num in range(page_count):
                try:
                    page = doc[page_num]
                    text = page.get_text()
                    
                    # Clean text
                    cleaned_text = " ".join(text.split()).strip()
                    
                    if cleaned_text:
                        result["page_texts"].append({
                            "page_number": page_num + 1,
                            "text": cleaned_text,
                            "char_count": len(cleaned_text),
                            "word_count": len(cleaned_text.split())
                        })
                        
                        result["full_text"] += f"\n\n--- Page {page_num + 1} ---\n\n{cleaned_text}"
                    
                    # Progress update
                    if (page_num + 1) % 10 == 0 or (page_num + 1) == page_count:
                        logger.info(f"Processed {page_num + 1}/{page_count} pages")
                        
                except Exception as e:
                    logger.warning(f"Error processing page {page_num + 1}: {e}")
                    continue
            
            # Close document immediately after processing
            doc.close()
            
            # Calculate final statistics
            result["total_characters"] = len(result["full_text"])
            result["total_words"] = len(result["full_text"].split())
            
            logger.info(f"Successfully extracted text from {page_count} pages")
            logger.info(f"Total characters: {result['total_characters']:,}")
            logger.info(f"Total words: {result['total_words']:,}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {str(e)}")
            return {}

if __name__ == "__main__":
    # Test the simple processor
    processor = SimplePDFProcessor()
    test_pdf = Path("pdfSources/Lora.pdf")
    
    if test_pdf.exists():
        result = processor.extract_text_from_pdf(test_pdf)
        if result:
            print("✅ PDF processing successful!")
            print(f"Pages: {result['metadata']['total_pages']}")
            print(f"Characters: {result['total_characters']:,}")
            print(f"Words: {result['total_words']:,}")
        else:
            print("❌ PDF processing failed!")
    else:
        print(f"❌ Test PDF not found: {test_pdf}")
