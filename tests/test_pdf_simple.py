"""
Unit Tests for Simple PDF Ingestion Module - Educational Version

This module contains educational unit tests for the SimplePDFProcessor class.
These tests are designed to help undergraduate students understand:
1. How to test PDF processing functionality
2. How to handle file operations in tests
3. How to validate extracted text and metadata
4. Common edge cases and error handling

Test Categories:
1. PDFProcessor initialization
2. PDF file validation
3. Text extraction functionality
4. Metadata extraction
5. Error handling and edge cases

Author: Educational Module for USNA Embedding Model Project
Date: 2024
"""

import unittest
import tempfile
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Add parent directory to path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pdf_ingestion_simple import SimplePDFProcessor


class TestSimplePDFProcessor(unittest.TestCase):
    """Test cases for SimplePDFProcessor class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # This method runs before each test
        # It creates a fresh SimplePDFProcessor instance for each test
        self.processor = SimplePDFProcessor()
    
    def test_processor_initialization(self):
        """Test that SimplePDFProcessor initializes correctly."""
        # Test that we can create a SimplePDFProcessor instance
        processor = SimplePDFProcessor()
        self.assertIsInstance(processor, SimplePDFProcessor)
    
    def test_extract_text_from_pdf_with_nonexistent_file(self):
        """Test handling of non-existent PDF files."""
        # Test with a file that doesn't exist
        result = self.processor.extract_text_from_pdf(Path("nonexistent.pdf"))
        
        # Should return empty dict for non-existent files
        self.assertEqual(result, {})
    
    def test_extract_text_from_pdf_with_invalid_path(self):
        """Test handling of invalid file paths."""
        # Test with None (this will raise TypeError, which is expected)
        with self.assertRaises(TypeError):
            self.processor.extract_text_from_pdf(None)
        
        # Test with empty string
        result = self.processor.extract_text_from_pdf("")
        self.assertEqual(result, {})
    
    def test_extract_text_from_pdf_with_non_pdf_file(self):
        """Test handling of non-PDF files."""
        # Create a temporary text file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as temp_file:
            temp_file.write("This is not a PDF file.")
            temp_file_path = Path(temp_file.name)
        
        try:
            # Try to process the text file as PDF
            result = self.processor.extract_text_from_pdf(temp_file_path)
            
            # Should return empty dict for non-PDF files
            self.assertEqual(result, {})
        finally:
            # Clean up the temporary file
            temp_file_path.unlink(missing_ok=True)
    
    @patch('fitz.open')
    def test_extract_text_from_pdf_success(self, mock_fitz_open):
        """Test successful PDF text extraction with mocked PyMuPDF."""
        # Create a mock PDF document
        mock_doc = MagicMock()
        mock_page = MagicMock()
        
        # Mock page content
        mock_page.get_text.return_value = "Sample PDF text content."
        mock_page.rect.width = 612.0
        mock_page.rect.height = 792.0
        
        # Mock document properties
        mock_doc.page_count = 1
        mock_doc.metadata = {
            'title': 'Test PDF',
            'author': 'Test Author',
            'subject': 'Test Subject',
            'creator': 'Test Creator'
        }
        mock_doc.__iter__ = lambda x: iter([mock_page])
        mock_doc.__getitem__ = lambda x, y: mock_page
        
        # Configure the mock
        mock_fitz_open.return_value = mock_doc
        
        # Create a temporary file path
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file_path = Path(temp_file.name)
        
        try:
            # Test the extraction
            result = self.processor.extract_text_from_pdf(temp_file_path)
            
            # Should return a dictionary with extracted data
            self.assertIsInstance(result, dict)
            self.assertIn('full_text', result)
            self.assertIn('page_texts', result)
            self.assertIn('metadata', result)
            self.assertIn('total_characters', result)
            self.assertIn('total_words', result)
            
            # Check that the text was extracted
            self.assertIn('Sample PDF text content.', result['full_text'])
            
            # Check metadata
            self.assertEqual(result['metadata']['total_pages'], 1)
            
        finally:
            # Clean up the temporary file
            temp_file_path.unlink(missing_ok=True)
    
    @patch('fitz.open')
    def test_extract_text_from_pdf_empty_pdf(self, mock_fitz_open):
        """Test handling of empty PDF files."""
        # Create a mock empty PDF document
        mock_doc = MagicMock()
        mock_page = MagicMock()
        
        # Mock empty page content
        mock_page.get_text.return_value = ""
        mock_page.rect.width = 612.0
        mock_page.rect.height = 792.0
        
        # Mock document properties
        mock_doc.page_count = 1
        mock_doc.metadata = {}
        mock_doc.__iter__ = lambda x: iter([mock_page])
        mock_doc.__getitem__ = lambda x, y: mock_page
        
        # Configure the mock
        mock_fitz_open.return_value = mock_doc
        
        # Create a temporary file path
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file_path = Path(temp_file.name)
        
        try:
            # Test the extraction
            result = self.processor.extract_text_from_pdf(temp_file_path)
            
            # Should return a dictionary even for empty PDFs
            self.assertIsInstance(result, dict)
            self.assertEqual(result['full_text'], "")
            self.assertEqual(result['total_characters'], 0)
            self.assertEqual(result['total_words'], 0)
            
        finally:
            # Clean up the temporary file
            temp_file_path.unlink(missing_ok=True)
    
    @patch('fitz.open')
    def test_extract_text_from_pdf_multiple_pages(self, mock_fitz_open):
        """Test extraction from multi-page PDF files."""
        # Create mock pages
        mock_page1 = MagicMock()
        mock_page1.get_text.return_value = "Page 1 content."
        mock_page1.rect.width = 612.0
        mock_page1.rect.height = 792.0
        
        mock_page2 = MagicMock()
        mock_page2.get_text.return_value = "Page 2 content."
        mock_page2.rect.width = 612.0
        mock_page2.rect.height = 792.0
        
        # Create a mock PDF document with multiple pages
        mock_doc = MagicMock()
        mock_doc.page_count = 2
        mock_doc.metadata = {'title': 'Multi-page PDF'}
        mock_doc.__iter__ = lambda x: iter([mock_page1, mock_page2])
        mock_doc.__getitem__ = lambda x, y: [mock_page1, mock_page2][y]
        
        # Configure the mock
        mock_fitz_open.return_value = mock_doc
        
        # Create a temporary file path
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file_path = Path(temp_file.name)
        
        try:
            # Test the extraction
            result = self.processor.extract_text_from_pdf(temp_file_path)
            
            # Should return data for multiple pages
            self.assertIsInstance(result, dict)
            self.assertEqual(result['metadata']['total_pages'], 2)
            self.assertEqual(len(result['page_texts']), 2)
            
            # Check that both pages' content is included
            full_text = result['full_text']
            self.assertIn('Page 1 content.', full_text)
            self.assertIn('Page 2 content.', full_text)
            
        finally:
            # Clean up the temporary file
            temp_file_path.unlink(missing_ok=True)
    
    def test_extract_text_from_pdf_with_real_file(self):
        """Test extraction with a real PDF file if available."""
        # Check if the sample PDF exists
        sample_pdf = Path("../pdfSources/Lora.pdf")
        if sample_pdf.exists():
            # Test with the real PDF file
            result = self.processor.extract_text_from_pdf(sample_pdf)
            
            # Should return a dictionary with extracted data
            self.assertIsInstance(result, dict)
            self.assertIn('full_text', result)
            self.assertIn('page_texts', result)
            self.assertIn('metadata', result)
            
            # Should have extracted some text
            self.assertGreater(len(result['full_text']), 0)
            self.assertGreater(result['total_characters'], 0)
            self.assertGreater(result['total_words'], 0)
            
            print(f"\n=== Real PDF Test Results ===")
            print(f"Total pages: {result['metadata']['total_pages']}")
            print(f"Total characters: {result['total_characters']}")
            print(f"Total words: {result['total_words']}")
            print(f"First 100 characters: {result['full_text'][:100]}...")
        else:
            # Skip the test if no real PDF is available
            self.skipTest("No sample PDF file available for testing")


class TestPDFProcessingEducationalExamples(unittest.TestCase):
    """Educational test cases to demonstrate PDF processing concepts."""
    
    def setUp(self):
        """Set up educational examples."""
        self.processor = SimplePDFProcessor()
    
    def test_pdf_processing_workflow(self):
        """Demonstrate the complete PDF processing workflow."""
        # Check if the sample PDF exists
        sample_pdf = Path("../pdfSources/Lora.pdf")
        if sample_pdf.exists():
            print(f"\n=== PDF Processing Workflow Demo ===")
            print(f"Processing PDF: {sample_pdf.name}")
            
            # Step 1: Extract text
            result = self.processor.extract_text_from_pdf(sample_pdf)
            
            if result:
                print(f"✅ Text extraction successful")
                print(f"   - Pages: {result['metadata']['total_pages']}")
                print(f"   - Characters: {result['total_characters']:,}")
                print(f"   - Words: {result['total_words']:,}")
                
                # Step 2: Show sample text
                sample_text = result['full_text'][:200]
                print(f"   - Sample text: {sample_text}...")
                
                # Step 3: Show page breakdown
                print(f"   - Page breakdown:")
                for i, page in enumerate(result['page_texts'][:3]):  # Show first 3 pages
                    print(f"     Page {page['page_number']}: {page['char_count']} chars, {page['word_count']} words")
                
                if len(result['page_texts']) > 3:
                    print(f"     ... and {len(result['page_texts']) - 3} more pages")
            else:
                print("❌ Text extraction failed")
        else:
            self.skipTest("No sample PDF file available for workflow demo")


if __name__ == '__main__':
    # Run the tests
    print("Running Simple PDF Processing Tests...")
    print("=" * 50)
    
    # Create a test suite
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    
    # Run the tests with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 50)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback}")
    
    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback}")
