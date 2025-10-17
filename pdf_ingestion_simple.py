"""
Simple PDF Ingestion Module - Educational Version for Undergraduate Learning

This module demonstrates how to extract text from PDF files using Python.
It's designed to be easy to understand for students learning about:
- File I/O operations
- PDF processing libraries
- Error handling
- Data structures (dictionaries)
- Type hints
- Logging

Key Concepts Covered:
1. PDF Processing: How to read and extract text from PDF documents
2. File Path Handling: Using pathlib.Path for cross-platform file operations
3. Error Handling: Try-except blocks for robust code
4. Data Organization: Structuring extracted data in dictionaries
5. Logging: Recording what the program is doing for debugging

Author: Educational Module for USNA Embedding Model Project
"""

# Import statements with educational comments
import fitz  # PyMuPDF - A powerful library for reading PDF files
             # Note: 'fitz' is the module name, but the package is called 'PyMuPDF'
             # This library can extract text, images, and metadata from PDFs

from pathlib import Path  # Modern Python way to handle file paths
                          # Path objects are more reliable than strings for file operations
                          # They work the same on Windows, Mac, and Linux

from typing import Dict, Any  # Type hints help document what data types functions expect
                              # Dict[str, Any] means a dictionary with string keys and any value types
                              # This helps catch errors and makes code easier to understand

import logging  # Built-in Python module for recording program activity
                # Useful for debugging and monitoring what your program is doing

# Configure logging - Set up how we want to record program activity
# This creates a format that shows: timestamp - level - message
logging.basicConfig(
    level=logging.INFO,  # Only show INFO level messages and above (INFO, WARNING, ERROR)
    format='%(asctime)s - %(levelname)s - %(message)s'  # Format: "2024-01-15 10:30:45 - INFO - Message"
)
logger = logging.getLogger(__name__)  # Create a logger specifically for this module

class SimplePDFProcessor:
    """
    A simple, robust PDF processor designed for educational purposes.
    
    This class demonstrates object-oriented programming concepts:
    - Classes and objects
    - Methods (functions inside classes)
    - Instance variables (data that belongs to each object)
    - Error handling and logging
    
    The processor can:
    1. Open PDF files safely
    2. Extract text from all pages
    3. Clean and organize the extracted text
    4. Provide detailed statistics about the document
    5. Handle errors gracefully
    """
    
    def __init__(self):
        """
        Initialize the PDF processor.
        
        The __init__ method is called automatically when you create a new object.
        This is where we set up any initial data or configuration.
        
        Example:
            processor = SimplePDFProcessor()  # This calls __init__ automatically
        """
        # Log that we've created a new processor instance
        # This helps us track when objects are created
        logger.info("SimplePDFProcessor initialized.")
    
    def extract_text_from_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract text from a PDF file using PyMuPDF.
        
        This method demonstrates several important programming concepts:
        1. Input validation - checking if files exist and are the right type
        2. Error handling - using try-except blocks to handle problems gracefully
        3. Data processing - extracting and cleaning text
        4. Data organization - structuring results in a dictionary
        5. Progress tracking - logging what's happening
        
        Args:
            pdf_path (Path): Path to the PDF file we want to process
                            Can be a string or Path object - we convert it to Path
            
        Returns:
            Dict[str, Any]: A dictionary containing:
                - "full_text": All text from all pages combined
                - "page_texts": List of dictionaries, one per page with text and stats
                - "metadata": Information about the file (name, pages, size)
                - "total_characters": Total number of characters extracted
                - "total_words": Total number of words extracted
                
        Example:
            processor = SimplePDFProcessor()
            result = processor.extract_text_from_pdf("document.pdf")
            print(f"Extracted {result['total_words']} words from {result['metadata']['total_pages']} pages")
        """
        # Convert input to Path object if it isn't already
        # This ensures we're working with a proper Path object regardless of input type
        pdf_path = Path(pdf_path)
        
        # Input validation - check if the file actually exists
        # This prevents errors later when we try to open the file
        if not pdf_path.exists():
            logger.error(f"PDF file not found: {pdf_path}")
            return {}  # Return empty dictionary to indicate failure
        
        # Check if the file has a .pdf extension
        # .suffix gets the file extension (e.g., ".pdf")
        # .lower() converts to lowercase for case-insensitive comparison
        if not pdf_path.suffix.lower() == '.pdf':
            logger.error(f"File is not a PDF: {pdf_path}")
            return {}  # Return empty dictionary to indicate failure
        
        # Use try-except to handle any errors that might occur during PDF processing
        # This is important because PDFs can be corrupted, password-protected, or have other issues
        try:
            logger.info(f"Opening PDF: {pdf_path.name}")
            
            # Open the PDF document using PyMuPDF (fitz)
            # We convert the Path to a string because fitz.open() expects a string path
            doc = fitz.open(str(pdf_path))
            
            # Get basic information about the PDF immediately
            # This tells us how many pages we need to process
            page_count = doc.page_count
            logger.info(f"PDF has {page_count} pages")
            
            # Initialize our result dictionary
            # This will store all the extracted data in an organized way
            result = {
                "full_text": "",        # Will contain all text from all pages combined
                "page_texts": [],       # List of dictionaries, one for each page
                "metadata": {           # Information about the file itself
                    "file_name": pdf_path.name,           # Just the filename (e.g., "document.pdf")
                    "total_pages": page_count,            # Number of pages in the PDF
                    "file_size": pdf_path.stat().st_size  # File size in bytes
                },
                "total_characters": 0,  # Will count total characters extracted
                "total_words": 0        # Will count total words extracted
            }
            
            # Extract text from each page using a for loop
            # range(page_count) creates a sequence: 0, 1, 2, ..., page_count-1
            for page_num in range(page_count):
                # Use try-except for each page in case individual pages have problems
                try:
                    # Get the specific page from the document
                    # doc[page_num] accesses the page at index page_num
                    page = doc[page_num]
                    
                    # Extract raw text from this page
                    # get_text() returns the text content as a string
                    text = page.get_text()
                    
                    # Clean the extracted text
                    # text.split() splits on whitespace and removes extra spaces
                    # " ".join() puts it back together with single spaces
                    # .strip() removes leading/trailing whitespace
                    cleaned_text = " ".join(text.split()).strip()
                    
                    # Only process pages that have actual text content
                    if cleaned_text:  # This checks if cleaned_text is not empty
                        # Create a dictionary with information about this page
                        page_info = {
                            "page_number": page_num + 1,  # Humans count from 1, computers from 0
                            "text": cleaned_text,         # The cleaned text content
                            "char_count": len(cleaned_text),  # Number of characters
                            "word_count": len(cleaned_text.split())  # Number of words
                        }
                        
                        # Add this page's information to our list
                        result["page_texts"].append(page_info)
                        
                        # Add this page's text to the full text with a page separator
                        # f-strings allow us to insert variables into strings
                        result["full_text"] += f"\n\n--- Page {page_num + 1} ---\n\n{cleaned_text}"
                    
                    # Show progress every 10 pages or on the last page
                    # This helps users know the program is still working on large PDFs
                    if (page_num + 1) % 10 == 0 or (page_num + 1) == page_count:
                        logger.info(f"Processed {page_num + 1}/{page_count} pages")
                        
                except Exception as e:
                    # If a single page fails, log the error but continue with other pages
                    # This makes the program more robust - one bad page won't stop everything
                    logger.warning(f"Error processing page {page_num + 1}: {e}")
                    continue  # Skip to the next page
            
            # Close the PDF document to free up memory
            # This is important for large files - we don't want to keep them open unnecessarily
            doc.close()
            
            # Calculate final statistics for the entire document
            # These give us summary information about what we extracted
            result["total_characters"] = len(result["full_text"])  # Count all characters
            result["total_words"] = len(result["full_text"].split())  # Count all words
            
            # Log success information with formatted numbers
            # The :, format adds commas to large numbers (e.g., 1,234 instead of 1234)
            logger.info(f"Successfully extracted text from {page_count} pages")
            logger.info(f"Total characters: {result['total_characters']:,}")
            logger.info(f"Total words: {result['total_words']:,}")
            
            # Return the complete result dictionary
            # This contains all the extracted text and metadata
            return result
            
        except Exception as e:
            # If anything goes wrong during PDF processing, log the error
            # and return an empty dictionary to indicate failure
            logger.error(f"Error processing PDF {pdf_path}: {str(e)}")
            return {}  # Empty dictionary indicates the operation failed
    
    def process_all_pdfs_in_folder(self, folder_path: Path, show_progress: bool = True) -> Dict[str, Any]:
        """
        Process all PDF files in a specified folder.
        
        This method demonstrates batch processing - handling multiple files at once.
        It's useful for processing research papers, documents, or any collection of PDFs.
        
        Args:
            folder_path: Path to the folder containing PDF files
            show_progress: Whether to show progress messages during processing
            
        Returns:
            Dictionary containing:
            - 'successful_files': List of successfully processed files with their data
            - 'failed_files': List of files that failed to process with error messages
            - 'total_files': Total number of PDF files found
            - 'successful_count': Number of files successfully processed
            - 'failed_count': Number of files that failed to process
            - 'total_pages': Total pages processed across all files
            - 'total_text_length': Total characters of text extracted
        """
        if show_progress:
            print(f"🔍 Scanning folder: {folder_path}")
        
        # Validate that the folder exists
        if not folder_path.exists():
            error_msg = f"Folder does not exist: {folder_path}"
            logger.error(error_msg)
            return {
                'successful_files': [],
                'failed_files': [{'file': str(folder_path), 'error': error_msg}],
                'total_files': 0,
                'successful_count': 0,
                'failed_count': 1,
                'total_pages': 0,
                'total_text_length': 0
            }
        
        if not folder_path.is_dir():
            error_msg = f"Path is not a directory: {folder_path}"
            logger.error(error_msg)
            return {
                'successful_files': [],
                'failed_files': [{'file': str(folder_path), 'error': error_msg}],
                'total_files': 0,
                'successful_count': 0,
                'failed_count': 1,
                'total_pages': 0,
                'total_text_length': 0
            }
        
        # Find all PDF files in the folder
        # The '**' means search recursively in subdirectories too
        # The '*.pdf' pattern matches files ending with .pdf
        pdf_files = list(folder_path.glob("**/*.pdf"))
        
        if show_progress:
            print(f"📄 Found {len(pdf_files)} PDF file(s)")
        
        if not pdf_files:
            if show_progress:
                print("⚠️  No PDF files found in the specified folder")
            return {
                'successful_files': [],
                'failed_files': [],
                'total_files': 0,
                'successful_count': 0,
                'failed_count': 0,
                'total_pages': 0,
                'total_text_length': 0
            }
        
        # Process each PDF file
        successful_files = []
        failed_files = []
        total_pages = 0
        total_text_length = 0
        
        for i, pdf_file in enumerate(pdf_files, 1):
            if show_progress:
                print(f"📖 Processing file {i}/{len(pdf_files)}: {pdf_file.name}")
            
            try:
                # Use the existing extract_text_from_pdf method
                result = self.extract_text_from_pdf(pdf_file)
                
                # Check if extraction was successful
                if result and 'full_text' in result and result['full_text']:
                    successful_files.append({
                        'file_path': str(pdf_file),
                        'file_name': pdf_file.name,
                        'data': result
                    })
                    total_pages += result.get('page_count', 0)
                    total_text_length += len(result.get('full_text', ''))
                    
                    if show_progress:
                        print(f"   ✅ Success: {result.get('page_count', 0)} pages, {len(result.get('full_text', ''))} characters")
                else:
                    failed_files.append({
                        'file': str(pdf_file),
                        'error': 'No text extracted or empty result'
                    })
                    if show_progress:
                        print(f"   ❌ Failed: No text extracted")
                        
            except Exception as e:
                error_msg = f"Error processing {pdf_file.name}: {str(e)}"
                failed_files.append({
                    'file': str(pdf_file),
                    'error': error_msg
                })
                logger.error(error_msg)
                if show_progress:
                    print(f"   ❌ Failed: {str(e)}")
        
        # Create summary result
        result = {
            'successful_files': successful_files,
            'failed_files': failed_files,
            'total_files': len(pdf_files),
            'successful_count': len(successful_files),
            'failed_count': len(failed_files),
            'total_pages': total_pages,
            'total_text_length': total_text_length
        }
        
        if show_progress:
            print(f"\n📊 Processing Summary:")
            print(f"   Total files: {result['total_files']}")
            print(f"   Successful: {result['successful_count']}")
            print(f"   Failed: {result['failed_count']}")
            print(f"   Total pages: {result['total_pages']}")
            print(f"   Total text: {result['total_text_length']:,} characters")
        
        return result

# This section only runs when the file is executed directly (not when imported)
# This is a common Python pattern for testing and demonstration code
if __name__ == "__main__":
    """
    Test section - demonstrates how to use the SimplePDFProcessor class.
    
    This code runs when you execute the file directly with: python pdf_ingestion_simple.py
    It shows students how to:
    1. Create an instance of the class
    2. Call methods on the instance
    3. Check if operations succeeded
    4. Access data from the returned dictionary
    """
    
    # Create a new instance of our PDF processor
    # This calls the __init__ method automatically
    processor = SimplePDFProcessor()
    
    # Define the path to our test PDF file
    # This assumes there's a PDF file in the pdfSources directory
    test_pdf = Path("pdfSources/Lora.pdf")
    
    # Check if the test file exists before trying to process it
    if test_pdf.exists():
        # Call our main method to extract text from the PDF
        result = processor.extract_text_from_pdf(test_pdf)
        
        # Check if the extraction was successful
        # An empty dictionary {} means it failed, a dictionary with data means it succeeded
        if result:  # This checks if result is not empty
            print("✅ PDF processing successful!")
            print(f"Pages: {result['metadata']['total_pages']}")
            print(f"Characters: {result['total_characters']:,}")
            print(f"Words: {result['total_words']:,}")
        else:
            print("❌ PDF processing failed!")
    else:
        print(f"❌ Test PDF not found: {test_pdf}")
        print("Make sure you have a PDF file in the pdfSources directory")
