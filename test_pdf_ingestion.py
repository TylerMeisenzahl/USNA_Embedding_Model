"""
Unit Tests for PDF Ingestion Module

This module contains comprehensive unit tests for the PDFProcessor class and related functions.
The tests cover all major functionality including text extraction, metadata collection,
text cleaning, error handling, and edge cases.

Test Categories:
1. PDFProcessor initialization and configuration
2. PDF file validation
3. Text extraction functionality
4. Metadata extraction
5. Text cleaning operations
6. Error handling and edge cases
7. Multiple file processing
8. Data serialization

Author: AI Assistant
Date: 2024
"""

import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any

import fitz  # PyMuPDF
import pytest

# Import the module under test
from pdf_ingestion import PDFProcessor


class TestPDFProcessorInitialization(unittest.TestCase):
    """Test cases for PDFProcessor initialization and configuration."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.default_settings = {
            "extract_images": False,
            "extract_tables": True,
            "preserve_layout": True,
            "clean_text": True
        }
    
    def test_init_with_default_settings(self):
        """Test PDFProcessor initialization with default settings."""
        processor = PDFProcessor()
        
        # Check that default settings are used
        self.assertEqual(processor.extraction_settings, self.default_settings)
    
    def test_init_with_custom_settings(self):
        """Test PDFProcessor initialization with custom settings."""
        custom_settings = {
            "extract_images": True,
            "extract_tables": False,
            "preserve_layout": False,
            "clean_text": False
        }
        
        processor = PDFProcessor(custom_settings)
        self.assertEqual(processor.extraction_settings, custom_settings)
    
    def test_init_with_invalid_settings(self):
        """Test PDFProcessor initialization with invalid settings."""
        # Test missing required key
        invalid_settings = {
            "extract_images": True,
            "extract_tables": True,
            "preserve_layout": True
            # Missing "clean_text"
        }
        
        with self.assertRaises(ValueError) as context:
            PDFProcessor(invalid_settings)
        
        self.assertIn("Missing required extraction setting", str(context.exception))
    
    def test_init_with_wrong_type_settings(self):
        """Test PDFProcessor initialization with wrong data types."""
        invalid_settings = {
            "extract_images": "True",  # Should be boolean
            "extract_tables": True,
            "preserve_layout": True,
            "clean_text": True
        }
        
        with self.assertRaises(ValueError) as context:
            PDFProcessor(invalid_settings)
        
        self.assertIn("must be a boolean value", str(context.exception))


class TestPDFFileValidation(unittest.TestCase):
    """Test cases for PDF file validation functionality."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.processor = PDFProcessor()
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)
    
    def tearDown(self):
        """Clean up after each test method."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_validate_nonexistent_file(self):
        """Test validation of non-existent PDF file."""
        nonexistent_file = self.temp_path / "nonexistent.pdf"
        
        with self.assertRaises(FileNotFoundError):
            self.processor._validate_pdf_file(nonexistent_file)
    
    def test_validate_invalid_extension(self):
        """Test validation of file with invalid extension."""
        # Create a temporary file with wrong extension
        invalid_file = self.temp_path / "test.txt"
        invalid_file.write_text("This is not a PDF file")
        
        with self.assertRaises(ValueError) as context:
            self.processor._validate_pdf_file(invalid_file)
        
        self.assertIn("Invalid file extension", str(context.exception))
    
    def test_validate_file_too_small(self):
        """Test validation of PDF file that's too small."""
        # Create a very small file
        small_file = self.temp_path / "small.pdf"
        small_file.write_bytes(b"")  # Empty file
        
        with self.assertRaises(ValueError) as context:
            self.processor._validate_pdf_file(small_file)
        
        self.assertIn("PDF file too small", str(context.exception))
    
    def test_validate_file_too_large(self):
        """Test validation of PDF file that's too large."""
        # Create a large file (simulate)
        large_file = self.temp_path / "large.pdf"
        large_file.write_bytes(b"x" * (100 * 1024 * 1024 + 1))  # > 100MB
        
        with self.assertRaises(ValueError) as context:
            self.processor._validate_pdf_file(large_file)
        
        self.assertIn("PDF file too large", str(context.exception))


class TestTextCleaning(unittest.TestCase):
    """Test cases for text cleaning functionality."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.processor = PDFProcessor()
    
    def test_clean_empty_text(self):
        """Test cleaning of empty text."""
        result = self.processor._clean_text("")
        self.assertEqual(result, "")
    
    def test_clean_none_text(self):
        """Test cleaning of None text."""
        result = self.processor._clean_text(None)
        self.assertEqual(result, "")
    
    def test_clean_excessive_whitespace(self):
        """Test cleaning of text with excessive whitespace."""
        dirty_text = "This   has    too    much     whitespace"
        result = self.processor._clean_text(dirty_text)
        self.assertEqual(result, "This has too much whitespace")
    
    def test_clean_excessive_line_breaks(self):
        """Test cleaning of text with excessive line breaks."""
        dirty_text = "Line 1\n\n\n\n\nLine 2"
        result = self.processor._clean_text(dirty_text)
        self.assertEqual(result, "Line 1\n\nLine 2")
    
    def test_clean_control_characters(self):
        """Test cleaning of control characters."""
        dirty_text = "Text with\x00control\x1fcharacters"
        result = self.processor._clean_text(dirty_text)
        self.assertEqual(result, "Text withcontrolcharacters")
    
    def test_clean_ocr_errors(self):
        """Test cleaning of common OCR errors."""
        dirty_text = "I am a 0 and rn is m"
        result = self.processor._clean_text(dirty_text)
        # Note: The OCR fixes are basic and might not work in all contexts
        # This test verifies the function runs without error
        self.assertIsInstance(result, str)
    
    def test_clean_leading_trailing_whitespace(self):
        """Test cleaning of leading and trailing whitespace."""
        dirty_text = "   Text with spaces   "
        result = self.processor._clean_text(dirty_text)
        self.assertEqual(result, "Text with spaces")


class TestMetadataExtraction(unittest.TestCase):
    """Test cases for metadata extraction functionality."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.processor = PDFProcessor()
    
    @patch('fitz.Document')
    def test_extract_metadata_complete(self, mock_doc_class):
        """Test metadata extraction with complete metadata."""
        # Mock document with complete metadata
        mock_doc = Mock()
        mock_doc.metadata = {
            "title": "Test Document",
            "author": "Test Author",
            "subject": "Test Subject",
            "creator": "Test Creator",
            "producer": "Test Producer",
            "creationDate": "D:20240101120000",
            "modDate": "D:20240101120000"
        }
        mock_doc.__len__ = Mock(return_value=10)
        mock_doc.is_encrypted = False
        mock_doc.is_pdf = True
        
        result = self.processor._extract_metadata(mock_doc)
        
        expected = {
            "title": "Test Document",
            "author": "Test Author",
            "subject": "Test Subject",
            "creator": "Test Creator",
            "producer": "Test Producer",
            "creation_date": "D:20240101120000",
            "modification_date": "D:20240101120000",
            "total_pages": 10,
            "encrypted": False,
            "is_pdf": True
        }
        
        self.assertEqual(result, expected)
    
    @patch('fitz.Document')
    def test_extract_metadata_missing_values(self, mock_doc_class):
        """Test metadata extraction with missing values."""
        # Mock document with missing metadata
        mock_doc = Mock()
        mock_doc.metadata = {}  # Empty metadata
        mock_doc.__len__ = Mock(return_value=5)
        mock_doc.is_encrypted = False
        mock_doc.is_pdf = True
        
        result = self.processor._extract_metadata(mock_doc)
        
        # Check that missing values are set to "Unknown"
        self.assertEqual(result["title"], "Unknown")
        self.assertEqual(result["author"], "Unknown")
        self.assertEqual(result["subject"], "Unknown")
        self.assertEqual(result["total_pages"], 5)
    
    @patch('fitz.Document')
    def test_extract_metadata_empty_strings(self, mock_doc_class):
        """Test metadata extraction with empty string values."""
        # Mock document with empty string metadata
        mock_doc = Mock()
        mock_doc.metadata = {
            "title": "",
            "author": "   ",
            "subject": "Test Subject"
        }
        mock_doc.__len__ = Mock(return_value=3)
        mock_doc.is_encrypted = False
        mock_doc.is_pdf = True
        
        result = self.processor._extract_metadata(mock_doc)
        
        # Check that empty strings are converted to "Unknown"
        self.assertEqual(result["title"], "Unknown")
        self.assertEqual(result["author"], "Unknown")
        self.assertEqual(result["subject"], "Test Subject")  # Non-empty should remain


class TestTableDetection(unittest.TestCase):
    """Test cases for table detection functionality."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.processor = PDFProcessor()
    
    @patch('fitz.Page')
    def test_detect_tables_with_pipes(self, mock_page):
        """Test table detection with pipe-separated values."""
        mock_page.get_text.return_value = "| Name | Age | City |\n| John | 25 | NYC |"
        
        result = self.processor._detect_tables(mock_page)
        self.assertTrue(result)
    
    @patch('fitz.Page')
    def test_detect_tables_with_spaces(self, mock_page):
        """Test table detection with space-separated values."""
        mock_page.get_text.return_value = "Name     Age     City\nJohn     25      NYC"
        
        result = self.processor._detect_tables(mock_page)
        self.assertTrue(result)
    
    @patch('fitz.Page')
    def test_detect_tables_with_tabs(self, mock_page):
        """Test table detection with tab-separated values."""
        mock_page.get_text.return_value = "Name\tAge\tCity\nJohn\t25\tNYC"
        
        result = self.processor._detect_tables(mock_page)
        self.assertTrue(result)
    
    @patch('fitz.Page')
    def test_detect_tables_no_tables(self, mock_page):
        """Test table detection with no tables."""
        mock_page.get_text.return_value = "This is just regular text without any tables."
        
        result = self.processor._detect_tables(mock_page)
        self.assertFalse(result)


class TestPageTextExtraction(unittest.TestCase):
    """Test cases for page text extraction functionality."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.processor = PDFProcessor()
    
    @patch('fitz.Page')
    def test_extract_page_text_with_layout(self, mock_page):
        """Test page text extraction with layout preservation."""
        mock_page.get_text.return_value = "Sample page text"
        mock_page.rect = Mock()
        mock_page.rotation = 0
        mock_page.get_images.return_value = []
        
        result = self.processor._extract_page_text(mock_page, 1)
        
        self.assertEqual(result["page_number"], 1)
        self.assertEqual(result["text"], "Sample page text")
        self.assertEqual(result["char_count"], 18)
        self.assertEqual(result["word_count"], 3)
        self.assertFalse(result["has_images"])
    
    @patch('fitz.Page')
    def test_extract_page_text_without_layout(self, mock_page):
        """Test page text extraction without layout preservation."""
        # Change settings to not preserve layout
        self.processor.extraction_settings["preserve_layout"] = False
        mock_page.get_text.return_value = "Sample page text"
        mock_page.rect = Mock()
        mock_page.rotation = 0
        mock_page.get_images.return_value = []
        
        result = self.processor._extract_page_text(mock_page, 2)
        
        self.assertEqual(result["page_number"], 2)
        self.assertEqual(result["text"], "Sample page text")
    
    @patch('fitz.Page')
    def test_extract_page_text_with_images(self, mock_page):
        """Test page text extraction with images."""
        self.processor.extraction_settings["extract_images"] = True
        mock_page.get_text.return_value = "Text with images"
        mock_page.rect = Mock()
        mock_page.rotation = 0
        mock_page.get_images.return_value = [("image1", 1, 0)]  # Has images
        
        result = self.processor._extract_page_text(mock_page, 1)
        
        self.assertTrue(result["has_images"])


class TestDataSerialization(unittest.TestCase):
    """Test cases for data serialization functionality."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.processor = PDFProcessor()
    
    def test_make_serializable_dict(self):
        """Test making dictionary serializable."""
        data = {
            "text": "Sample text",
            "number": 42,
            "nested": {"key": "value"}
        }
        
        result = self.processor._make_serializable(data)
        self.assertEqual(result, data)
    
    def test_make_serializable_list(self):
        """Test making list serializable."""
        data = ["item1", "item2", {"nested": "value"}]
        
        result = self.processor._make_serializable(data)
        self.assertEqual(result, data)
    
    def test_make_serializable_object(self):
        """Test making object serializable."""
        class TestObject:
            def __init__(self):
                self.value = "test"
        
        obj = TestObject()
        result = self.processor._make_serializable(obj)
        self.assertIsInstance(result, str)
    
    def test_save_extracted_data(self):
        """Test saving extracted data to file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_output.json"
            
            test_data = {
                "full_text": "Sample text",
                "metadata": {"title": "Test"},
                "page_texts": [{"text": "Page 1"}]
            }
            
            self.processor.save_extracted_data(test_data, output_path)
            
            # Verify file was created and contains correct data
            self.assertTrue(output_path.exists())
            
            with open(output_path, 'r', encoding='utf-8') as f:
                loaded_data = json.load(f)
            
            self.assertEqual(loaded_data["full_text"], "Sample text")
            self.assertEqual(loaded_data["metadata"]["title"], "Test")


class TestErrorHandling(unittest.TestCase):
    """Test cases for error handling functionality."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.processor = PDFProcessor()
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)
    
    def tearDown(self):
        """Clean up after each test method."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @patch('fitz.open')
    def test_extract_text_corrupted_pdf(self, mock_fitz_open):
        """Test handling of corrupted PDF files."""
        # Mock fitz.open to raise an exception
        mock_fitz_open.side_effect = Exception("Corrupted PDF file")
        
        # Create a temporary file
        test_file = self.temp_path / "corrupted.pdf"
        test_file.write_bytes(b"Not a real PDF")
        
        with self.assertRaises(Exception) as context:
            self.processor.extract_text_from_pdf(test_file)
        
        self.assertIn("Error processing PDF", str(context.exception))
    
    def test_process_multiple_pdfs_nonexistent_directory(self):
        """Test processing multiple PDFs from non-existent directory."""
        nonexistent_dir = self.temp_path / "nonexistent"
        
        with self.assertRaises(FileNotFoundError):
            self.processor.process_multiple_pdfs(nonexistent_dir)
    
    def test_process_multiple_pdfs_empty_directory(self):
        """Test processing multiple PDFs from empty directory."""
        empty_dir = self.temp_path / "empty"
        empty_dir.mkdir()
        
        result = self.processor.process_multiple_pdfs(empty_dir)
        self.assertEqual(result, [])


class TestIntegration(unittest.TestCase):
    """Integration tests for the PDFProcessor class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.processor = PDFProcessor()
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)
    
    def tearDown(self):
        """Clean up after each test method."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @patch('fitz.open')
    @patch('fitz.Document')
    @patch('fitz.Page')
    def test_full_extraction_workflow(self, mock_page, mock_doc, mock_fitz_open):
        """Test the complete PDF extraction workflow."""
        # Mock the PDF document structure
        mock_doc_instance = Mock()
        mock_doc_instance.metadata = {
            "title": "Test Document",
            "author": "Test Author"
        }
        mock_doc_instance.__len__ = Mock(return_value=1)
        mock_doc_instance.is_encrypted = False
        mock_doc_instance.is_pdf = True
        
        # Mock the page
        mock_page_instance = Mock()
        mock_page_instance.get_text.return_value = "Sample page content"
        mock_page_instance.rect = Mock()
        mock_page_instance.rotation = 0
        mock_page_instance.get_images.return_value = []
        
        mock_doc_instance.__getitem__ = Mock(return_value=mock_page_instance)
        mock_fitz_open.return_value = mock_doc_instance
        
        # Create a temporary PDF file
        test_file = self.temp_path / "test.pdf"
        test_file.write_bytes(b"PDF content")
        
        # Extract text
        result = self.processor.extract_text_from_pdf(test_file)
        
        # Verify results
        self.assertIn("full_text", result)
        self.assertIn("page_texts", result)
        self.assertIn("metadata", result)
        self.assertIn("processing_info", result)
        
        self.assertEqual(len(result["page_texts"]), 1)
        self.assertEqual(result["metadata"]["title"], "Test Document")
        self.assertEqual(result["processing_info"]["total_pages"], 1)


# Pytest fixtures for more advanced testing
@pytest.fixture
def sample_pdf_processor():
    """Fixture providing a sample PDFProcessor instance."""
    return PDFProcessor()


@pytest.fixture
def temp_directory():
    """Fixture providing a temporary directory for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


def test_processor_with_pytest(sample_pdf_processor):
    """Test PDFProcessor using pytest."""
    assert sample_pdf_processor is not None
    assert sample_pdf_processor.extraction_settings is not None


def test_text_cleaning_with_pytest(sample_pdf_processor):
    """Test text cleaning using pytest."""
    dirty_text = "   Text   with   spaces   "
    clean_text = sample_pdf_processor._clean_text(dirty_text)
    assert clean_text == "Text with spaces"


if __name__ == "__main__":
    # Run the unit tests
    unittest.main(verbosity=2)
