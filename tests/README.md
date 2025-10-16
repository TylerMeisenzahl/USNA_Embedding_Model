# Testing Guide for USNA Embedding Model Project

This directory contains test files that verify our code works correctly. Testing is a crucial part of software development that helps ensure our code behaves as expected.

## What is Testing?

Testing is the process of running your code with known inputs and checking that it produces the expected outputs. It's like having a robot that automatically checks your homework to make sure you got the right answers.

### Why Do We Test?

1. **Catch Bugs Early**: Find problems before users do
2. **Ensure Reliability**: Make sure code works consistently
3. **Document Behavior**: Tests show how code is supposed to work
4. **Enable Refactoring**: Change code safely knowing tests will catch issues
5. **Build Confidence**: Know that your code works correctly

## Test Files in This Directory

### `test_pdf_ingestion.py`
Tests the PDF text extraction functionality.

**What it tests:**
- PDF file validation (exists, correct format)
- Text extraction from PDF pages
- Error handling for corrupted files
- Metadata collection (page count, file size)
- Text cleaning and formatting

**Key concepts demonstrated:**
- File I/O testing
- Exception handling
- Data validation
- Mock objects (simulating files)

### `test_chunking_strategies.py`
Tests the text chunking algorithms.

**What it tests:**
- Fixed-length chunking with overlap
- Semantic chunking (paragraph/sentence boundaries)
- Recursive character splitting
- Edge cases (empty text, very short text)
- Chunk size validation

**Key concepts demonstrated:**
- Algorithm testing
- Boundary condition testing
- String manipulation validation
- Performance considerations

### `test_question_generator.py`
Tests the AI-powered question generation.

**What it tests:**
- Ollama API connection
- Question generation for text chunks
- Response parsing and cleaning
- Error handling for API failures
- Batch processing

**Key concepts demonstrated:**
- API testing
- Mock HTTP requests
- Text parsing validation
- Async operation testing

## How to Run Tests

### Prerequisites
Make sure you have pytest installed:
```bash
pip install pytest
```

### Running All Tests
```bash
# From the project root directory
pytest tests/

# Or with more verbose output
pytest tests/ -v
```

### Running Specific Test Files
```bash
# Test only PDF ingestion
pytest tests/test_pdf_ingestion.py

# Test only chunking strategies
pytest tests/test_chunking_strategies.py

# Test only question generation
pytest tests/test_question_generator.py
```

### Running Specific Test Functions
```bash
# Test a specific function
pytest tests/test_pdf_ingestion.py::test_extract_text_from_pdf

# Test functions matching a pattern
pytest tests/ -k "test_chunking"
```

## Understanding Test Output

### Successful Test Run
```
========================= test session starts =========================
tests/test_pdf_ingestion.py::test_extract_text_from_pdf PASSED [ 25%]
tests/test_chunking_strategies.py::test_fixed_length_chunking PASSED [ 50%]
tests/test_question_generator.py::test_generate_questions PASSED [ 75%]
tests/test_question_generator.py::test_ollama_connection PASSED [100%]
========================= 4 passed in 2.34s =========================
```

### Failed Test Run
```
========================= test session starts =========================
tests/test_pdf_ingestion.py::test_extract_text_from_pdf FAILED [ 25%]
tests/test_chunking_strategies.py::test_fixed_length_chunking PASSED [ 50%]

================================ FAILURES ================================
_________________ test_extract_text_from_pdf _________________

def test_extract_text_from_pdf():
    processor = SimplePDFProcessor()
    result = processor.extract_text_from_pdf("nonexistent.pdf")
>   assert result["total_pages"] == 0
E   AssertionError: assert {} == 0
E    +  where {} = result["total_pages"]

tests/test_pdf_ingestion.py:45: AssertionError
========================= 1 failed, 1 passed in 1.23s =========================
```

## Test Structure and Concepts

### Test Functions
Test functions start with `test_` and contain assertions that check expected behavior:

```python
def test_something():
    # Arrange: Set up test data
    input_data = "test input"
    
    # Act: Call the function being tested
    result = my_function(input_data)
    
    # Assert: Check the result
    assert result == "expected output"
```

### Assertions
Assertions are statements that check if something is true:

```python
assert condition, "Error message if condition is false"

# Examples:
assert result == expected_value
assert len(items) > 0
assert "error" not in response
assert isinstance(result, dict)
```

### Fixtures
Fixtures are reusable test components:

```python
@pytest.fixture
def sample_pdf():
    """Create a test PDF file for testing."""
    # Setup code here
    yield test_file_path
    # Cleanup code here
```

### Mocking
Mocking simulates external dependencies:

```python
from unittest.mock import patch, MagicMock

@patch('requests.post')
def test_api_call(mock_post):
    mock_post.return_value.json.return_value = {"status": "success"}
    # Test code that uses requests.post
```

## Common Testing Patterns

### 1. Testing Success Cases
```python
def test_success_case():
    result = function_under_test(valid_input)
    assert result is not None
    assert result["status"] == "success"
```

### 2. Testing Error Cases
```python
def test_error_case():
    with pytest.raises(ValueError):
        function_under_test(invalid_input)
```

### 3. Testing Edge Cases
```python
def test_empty_input():
    result = function_under_test("")
    assert result == []
```

### 4. Testing with Different Inputs
```python
@pytest.mark.parametrize("input,expected", [
    ("hello", "HELLO"),
    ("world", "WORLD"),
    ("", ""),
])
def test_uppercase(input, expected):
    assert uppercase_function(input) == expected
```

## Debugging Failed Tests

### 1. Read the Error Message
The error message tells you:
- Which test failed
- What was expected vs. what was received
- Where the failure occurred

### 2. Add Print Statements
```python
def test_something():
    result = my_function(input)
    print(f"Result: {result}")  # Debug output
    assert result == expected
```

### 3. Use pytest's Built-in Debugging
```bash
# Drop into debugger on failure
pytest --pdb

# Show local variables on failure
pytest -l
```

### 4. Run Tests in Verbose Mode
```bash
pytest -v -s  # Verbose output with print statements
```

## Best Practices

### 1. Write Clear Test Names
```python
# Good
def test_extract_text_from_valid_pdf():
def test_handle_corrupted_pdf_file():
def test_chunking_with_zero_overlap():

# Bad
def test1():
def test_pdf():
def test_chunking():
```

### 2. Test One Thing at a Time
```python
# Good - each test focuses on one behavior
def test_valid_pdf_extraction():
def test_invalid_pdf_handling():
def test_empty_pdf_handling():

# Bad - one test tries to test everything
def test_pdf_processing():
```

### 3. Use Descriptive Assertions
```python
# Good
assert len(chunks) == expected_count, f"Expected {expected_count} chunks, got {len(chunks)}"

# Bad
assert len(chunks) == expected_count
```

### 4. Clean Up After Tests
```python
@pytest.fixture
def temp_file():
    file_path = "temp_test.txt"
    yield file_path
    # Cleanup
    if os.path.exists(file_path):
        os.remove(file_path)
```

## Troubleshooting Common Issues

### Import Errors
If you get import errors, make sure you're running tests from the project root:
```bash
# From project root (where config.py is located)
pytest tests/
```

### Missing Dependencies
Install required packages:
```bash
pip install pytest pytest-mock
```

### Ollama Connection Issues
Some tests require Ollama to be running. If you don't have Ollama set up:
```bash
# Skip tests that require Ollama
pytest tests/ -m "not ollama"
```

### File Permission Issues
Make sure you have write permissions in the project directory for creating test files.

## Learning Resources

- [pytest Documentation](https://docs.pytest.org/)
- [Python Testing Best Practices](https://realpython.com/python-testing/)
- [Mock Objects in Python](https://realpython.com/python-mock-library/)
- [Test-Driven Development](https://en.wikipedia.org/wiki/Test-driven_development)

## Exercise: Write Your Own Test

Try writing a test for a simple function:

```python
def add_numbers(a, b):
    """Add two numbers together."""
    return a + b

# Your test here:
def test_add_numbers():
    # TODO: Write assertions to test this function
    pass
```

**Test cases to consider:**
- Two positive numbers
- Two negative numbers
- One positive, one negative
- Zero values
- Decimal numbers

Remember: Good tests help you understand how code should work and catch problems before they reach users!
