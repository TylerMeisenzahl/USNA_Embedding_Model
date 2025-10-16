"""
PDF Ingestion Module for EmbeddingGemma Pipeline

This module handles the extraction of text content from PDF documents using PyMuPDF (fitz).
It provides comprehensive text extraction capabilities with metadata preservation,
text cleaning, and error handling.

Key Features:
- Multi-page PDF processing
- Metadata extraction (title, author, creation date, etc.)
- Text cleaning and normalization
- Error handling and validation
- Support for different PDF formats and layouts

Author: AI Assistant
Date: 2024
"""

import os
import re
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from datetime import datetime

import fitz  # PyMuPDF
import PyPDF2
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from config import (
    PDF_INPUT_DIR, 
    PROCESSED_DATA_DIR, 
    PDF_EXTRACTION_SETTINGS,
    VALIDATION_CONFIG,
    ERROR_HANDLING,
    LOGGING_CONFIG
)

# Set up logging
logging.basicConfig(
    level=getattr(logging, LOGGING_CONFIG["level"]),
    format=LOGGING_CONFIG["format"],
    handlers=[
        logging.FileHandler(LOGGING_CONFIG["log_file"]),
        logging.StreamHandler() if LOGGING_CONFIG["console_output"] else logging.NullHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set up rich console for better output formatting
console = Console()


class PDFProcessor:
    """
    A comprehensive PDF processing class that handles text extraction,
    metadata collection, and text cleaning for the embedding pipeline.
    
    This class provides methods to:
    1. Extract text from PDF documents while preserving structure
    2. Collect document metadata (title, author, dates, etc.)
    3. Clean and normalize extracted text
    4. Handle various PDF formats and edge cases
    5. Validate extracted content
    """
    
    def __init__(self, extraction_settings: Optional[Dict[str, Any]] = None):
        """
        Initialize the PDF processor with extraction settings.
        
        Args:
            extraction_settings (Optional[Dict[str, Any]]): Custom extraction settings.
                If None, uses default settings from config.py
        """
        self.extraction_settings = extraction_settings or PDF_EXTRACTION_SETTINGS
        self.console = Console()
        
        # Validate extraction settings
        self._validate_extraction_settings()
        
        logger.info("PDFProcessor initialized with settings: %s", self.extraction_settings)
    
    def _validate_extraction_settings(self) -> None:
        """
        Validate the extraction settings to ensure they contain valid values.
        
        Raises:
            ValueError: If extraction settings are invalid
        """
        required_keys = ["extract_images", "extract_tables", "preserve_layout", "clean_text"]
        
        for key in required_keys:
            if key not in self.extraction_settings:
                raise ValueError(f"Missing required extraction setting: {key}")
            
            if not isinstance(self.extraction_settings[key], bool):
                raise ValueError(f"Extraction setting '{key}' must be a boolean value")
        
        logger.debug("Extraction settings validation passed")
    
    def extract_text_from_pdf(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Extract text content and metadata from a PDF document.
        
        This is the main method for processing PDF files. It:
        1. Validates the input file
        2. Opens the PDF document
        3. Extracts text from each page
        4. Collects document metadata
        5. Cleans and normalizes the text
        6. Returns structured data
        
        Args:
            pdf_path (Union[str, Path]): Path to the PDF file
            
        Returns:
            Dict[str, Any]: Dictionary containing:
                - full_text: Complete extracted text
                - page_texts: List of page-wise text with metadata
                - metadata: Document metadata
                - processing_info: Processing statistics and info
                
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            ValueError: If PDF file is invalid or corrupted
            Exception: For other processing errors
        """
        pdf_path = Path(pdf_path)
        
        # Validate input file
        self._validate_pdf_file(pdf_path)
        
        logger.info(f"Starting PDF text extraction for: {pdf_path}")
        
        try:
            # Open PDF document
            doc = fitz.open(str(pdf_path))
            
            # Initialize result structure
            result = {
                "full_text": "",
                "page_texts": [],
                "metadata": {},
                "processing_info": {
                    "file_path": str(pdf_path),
                    "file_size": pdf_path.stat().st_size,
                    "processing_timestamp": datetime.now().isoformat(),
                    "extraction_settings": self.extraction_settings
                }
            }
            
            # Extract metadata
            result["metadata"] = self._extract_metadata(doc)
            
            # Get page count for progress tracking
            page_count = doc.page_count
            
            # Extract text from each page
            logger.info(f"Extracting text from {page_count} pages...")
            
            for page_num in range(page_count):
                page = doc[page_num]
                page_data = self._extract_page_text(page, page_num + 1)
                result["page_texts"].append(page_data)
                result["full_text"] += f"\n\n--- Page {page_num + 1} ---\n\n{page_data['text']}"
                
                # Simple progress indication
                if (page_num + 1) % 10 == 0 or (page_num + 1) == page_count:
                    logger.info(f"Processed {page_num + 1}/{page_count} pages")
            
            # Clean the full text if requested
            if self.extraction_settings["clean_text"]:
                result["full_text"] = self._clean_text(result["full_text"])
            
            # Add processing statistics
            result["processing_info"].update({
                "total_pages": page_count,
                "total_characters": len(result["full_text"]),
                "total_words": len(result["full_text"].split()),
                "average_chars_per_page": len(result["full_text"]) // page_count if page_count > 0 else 0,
                "average_words_per_page": len(result["full_text"].split()) // page_count if page_count > 0 else 0
            })
            
            # Close document
            doc.close()
            
            logger.info(f"Successfully extracted text from {page_count} pages")
            return result
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {str(e)}")
            raise
    
    def _validate_pdf_file(self, pdf_path: Path) -> None:
        """
        Validate that the PDF file exists and meets size requirements.
        
        Args:
            pdf_path (Path): Path to the PDF file
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file doesn't meet size requirements
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        if not pdf_path.suffix.lower() in VALIDATION_CONFIG["allowed_pdf_extensions"]:
            raise ValueError(f"Invalid file extension. Allowed: {VALIDATION_CONFIG['allowed_pdf_extensions']}")
        
        file_size = pdf_path.stat().st_size
        
        if file_size < VALIDATION_CONFIG["min_pdf_size"]:
            raise ValueError(f"PDF file too small: {file_size} bytes (minimum: {VALIDATION_CONFIG['min_pdf_size']} bytes)")
        
        if file_size > VALIDATION_CONFIG["max_pdf_size"]:
            raise ValueError(f"PDF file too large: {file_size} bytes (maximum: {VALIDATION_CONFIG['max_pdf_size']} bytes)")
        
        logger.debug(f"PDF file validation passed: {pdf_path} ({file_size} bytes)")
    
    def _extract_metadata(self, doc: fitz.Document) -> Dict[str, Any]:
        """
        Extract metadata from the PDF document.
        
        Args:
            doc (fitz.Document): Open PDF document
            
        Returns:
            Dict[str, Any]: Document metadata
        """
        metadata = doc.metadata
        
        # Standardize metadata keys and handle missing values
        standardized_metadata = {
            "title": metadata.get("title", "Unknown"),
            "author": metadata.get("author", "Unknown"),
            "subject": metadata.get("subject", "Unknown"),
            "creator": metadata.get("creator", "Unknown"),
            "producer": metadata.get("producer", "Unknown"),
            "creation_date": metadata.get("creationDate", "Unknown"),
            "modification_date": metadata.get("modDate", "Unknown"),
            "total_pages": doc.page_count,
            "encrypted": doc.is_encrypted,
            "is_pdf": doc.is_pdf
        }
        
        # Clean up metadata values
        for key, value in standardized_metadata.items():
            if isinstance(value, str) and value.strip() == "":
                standardized_metadata[key] = "Unknown"
        
        logger.debug(f"Extracted metadata: {standardized_metadata}")
        return standardized_metadata
    
    def _extract_page_text(self, page: fitz.Page, page_number: int) -> Dict[str, Any]:
        """
        Extract text from a single PDF page.
        
        Args:
            page (fitz.Page): PDF page object
            page_number (int): Page number (1-indexed)
            
        Returns:
            Dict[str, Any]: Page text data with metadata
        """
        # Extract text using different methods based on settings
        if self.extraction_settings["preserve_layout"]:
            # Use get_text() with layout preservation
            page_text = page.get_text()
        else:
            # Use get_text() without layout preservation (faster)
            page_text = page.get_text("text")
        
        # Clean the page text if requested
        if self.extraction_settings["clean_text"]:
            page_text = self._clean_text(page_text)
        
        # Calculate page statistics
        char_count = len(page_text)
        word_count = len(page_text.split()) if page_text.strip() else 0
        
        # Extract additional page information
        page_info = {
            "page_number": page_number,
            "text": page_text,
            "char_count": char_count,
            "word_count": word_count,
            "rect": page.rect,  # Page dimensions
            "rotation": page.rotation,  # Page rotation
            "has_images": len(page.get_images()) > 0 if self.extraction_settings["extract_images"] else False,
            "has_tables": self._detect_tables(page) if self.extraction_settings["extract_tables"] else False
        }
        
        logger.debug(f"Extracted text from page {page_number}: {char_count} chars, {word_count} words")
        return page_info
    
    def _detect_tables(self, page: fitz.Page) -> bool:
        """
        Detect if a page contains tables (simple heuristic).
        
        Args:
            page (fitz.Page): PDF page object
            
        Returns:
            bool: True if tables are detected, False otherwise
        """
        # Simple table detection based on text layout
        # This is a basic implementation - more sophisticated methods could be added
        text = page.get_text()
        
        # Look for patterns that might indicate tables
        table_indicators = [
            r'\|\s*\w+\s*\|',  # Pipe-separated values
            r'\s{3,}\w+\s{3,}',  # Multiple spaces between words
            r'\t\w+\t',  # Tab-separated values
        ]
        
        for pattern in table_indicators:
            if re.search(pattern, text):
                return True
        
        return False
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.
        
        This method performs various text cleaning operations:
        1. Remove excessive whitespace
        2. Normalize line breaks
        3. Remove special characters that might interfere with processing
        4. Fix common OCR errors
        
        Args:
            text (str): Raw extracted text
            
        Returns:
            str: Cleaned and normalized text
        """
        if not text:
            return ""
        
        # Remove excessive whitespace and normalize
        text = re.sub(r'\s+', ' ', text)
        
        # Remove excessive line breaks
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        # Remove special characters that might cause issues
        # Keep basic punctuation but remove control characters
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        # Fix common OCR errors (basic examples)
        ocr_fixes = {
            r'\bl\b': 'I',  # lowercase 'l' to uppercase 'I' in certain contexts
            r'\b0\b': 'O',  # '0' to 'O' in certain contexts
            r'rn': 'm',     # 'rn' to 'm' (common OCR error)
        }
        
        for pattern, replacement in ocr_fixes.items():
            text = re.sub(pattern, replacement, text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        logger.debug(f"Text cleaning completed: {len(text)} characters")
        return text
    
    def process_multiple_pdfs(self, pdf_directory: Union[str, Path]) -> List[Dict[str, Any]]:
        """
        Process multiple PDF files from a directory.
        
        Args:
            pdf_directory (Union[str, Path]): Directory containing PDF files
            
        Returns:
            List[Dict[str, Any]]: List of processed PDF results
            
        Raises:
            FileNotFoundError: If directory doesn't exist
        """
        pdf_directory = Path(pdf_directory)
        
        if not pdf_directory.exists():
            raise FileNotFoundError(f"Directory not found: {pdf_directory}")
        
        # Find all PDF files in the directory
        pdf_files = list(pdf_directory.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning(f"No PDF files found in directory: {pdf_directory}")
            return []
        
        logger.info(f"Found {len(pdf_files)} PDF files to process")
        
        results = []
        failed_files = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console
        ) as progress:
            task = progress.add_task("Processing PDF files...", total=len(pdf_files))
            
            for pdf_file in pdf_files:
                try:
                    result = self.extract_text_from_pdf(pdf_file)
                    results.append(result)
                    logger.info(f"Successfully processed: {pdf_file.name}")
                    
                except Exception as e:
                    failed_files.append((pdf_file.name, str(e)))
                    logger.error(f"Failed to process {pdf_file.name}: {str(e)}")
                    
                    if not ERROR_HANDLING["continue_on_error"]:
                        raise
                
                progress.update(task, advance=1)
        
        # Log summary
        logger.info(f"Processing complete: {len(results)} successful, {len(failed_files)} failed")
        
        if failed_files:
            logger.warning("Failed files:")
            for filename, error in failed_files:
                logger.warning(f"  - {filename}: {error}")
        
        return results
    
    def save_extracted_data(self, data: Dict[str, Any], output_path: Union[str, Path]) -> None:
        """
        Save extracted PDF data to a JSON file.
        
        Args:
            data (Dict[str, Any]): Extracted PDF data
            output_path (Union[str, Path]): Output file path
        """
        import json
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert any non-serializable objects to strings
        serializable_data = self._make_serializable(data)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved extracted data to: {output_path}")
    
    def _make_serializable(self, obj: Any) -> Any:
        """
        Convert objects to JSON-serializable format.
        
        Args:
            obj (Any): Object to make serializable
            
        Returns:
            Any: JSON-serializable version of the object
        """
        if isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif hasattr(obj, '__dict__'):
            return str(obj)
        else:
            return obj


def main():
    """
    Main function to demonstrate PDF processing capabilities.
    This function can be used for testing and as an example of how to use the PDFProcessor class.
    """
    console.print("🔍 PDF Ingestion Module - Demonstration", style="bold blue")
    
    # Initialize PDF processor
    processor = PDFProcessor()
    
    # Check if PDF input directory exists and has files
    if not PDF_INPUT_DIR.exists():
        console.print(f"⚠️  PDF input directory not found: {PDF_INPUT_DIR}", style="yellow")
        console.print("Please create the directory and add some PDF files to test the processor.")
        return
    
    pdf_files = list(PDF_INPUT_DIR.glob("*.pdf"))
    
    if not pdf_files:
        console.print(f"⚠️  No PDF files found in: {PDF_INPUT_DIR}", style="yellow")
        console.print("Please add some PDF files to test the processor.")
        return
    
    console.print(f"📁 Found {len(pdf_files)} PDF files to process")
    
    # Process the first PDF file as an example
    sample_pdf = pdf_files[0]
    console.print(f"🔧 Processing sample file: {sample_pdf.name}")
    
    try:
        # Extract text from the sample PDF
        result = processor.extract_text_from_pdf(sample_pdf)
        
        # Display results
        console.print("✅ PDF processing completed successfully!")
        console.print(f"📄 Pages processed: {result['processing_info']['total_pages']}")
        console.print(f"📝 Total characters: {result['processing_info']['total_characters']}")
        console.print(f"📊 Total words: {result['processing_info']['total_words']}")
        
        # Show metadata
        metadata = result['metadata']
        console.print("\n📋 Document Metadata:")
        console.print(f"  Title: {metadata['title']}")
        console.print(f"  Author: {metadata['author']}")
        console.print(f"  Pages: {metadata['total_pages']}")
        
        # Save results
        output_file = PROCESSED_DATA_DIR / f"extracted_{sample_pdf.stem}.json"
        processor.save_extracted_data(result, output_file)
        console.print(f"💾 Results saved to: {output_file}")
        
    except Exception as e:
        console.print(f"❌ Error processing PDF: {str(e)}", style="red")
        logger.error(f"Error in main function: {str(e)}")


if __name__ == "__main__":
    main()
