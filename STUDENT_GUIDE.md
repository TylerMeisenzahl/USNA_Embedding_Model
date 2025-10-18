# Student Guide - USNA Embedding Model Pipeline

This guide provides detailed explanations of key concepts, Python programming topics, and troubleshooting tips for the USNA Embedding Model Pipeline project.

## 🚀 GPU Acceleration Setup

### Hardware Requirements
- **NVIDIA GPU** with CUDA support (RTX 4070, RTX 4080, RTX 4090, etc.)
- **CUDA 12.x** compatible drivers
- **12GB+ VRAM** recommended for optimal performance

### Installation Steps

1. **Install NVIDIA Drivers**
   - Download from: https://www.nvidia.com/drivers/
   - Install the latest Game Ready or Studio drivers
   - Verify with: `nvidia-smi` in terminal

2. **Install PyTorch with CUDA Support**
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```

3. **Install Additional ML Libraries**
   ```bash
   pip install transformers>=4.35.0 sentence-transformers>=2.2.2
   ```

4. **Verify GPU Setup**
   - Run the GPU verification cell in `01_exploration_notebook.ipynb`
   - Check that PyTorch detects your GPU
   - Test tensor operations on GPU

### Performance Benefits
- **10-50x faster** embedding generation
- **Larger batch sizes** for better throughput
- **Automatic GPU detection** in the pipeline
- **Memory optimization** for your specific GPU

### Troubleshooting GPU Issues
- **CUDA out of memory**: Reduce batch size in `config.py`
- **GPU not detected**: Check NVIDIA drivers and CUDA installation
- **Ollama not using GPU**: Ollama automatically uses GPU if available

## 📚 Glossary of Key Terms

### AI and Machine Learning Terms

**Embedding**
- A numerical representation of text that captures its meaning
- Think of it as translating text into numbers that computers can understand
- Similar texts have similar embeddings (close numbers)
- Example: "cat" and "feline" would have similar embeddings

**Chunking**
- Breaking long text into smaller, manageable pieces
- Necessary because AI models have limits on input length
- Different strategies: fixed-length, semantic, recursive
- Overlap between chunks helps maintain context

**LLM (Large Language Model)**
- AI models trained on vast amounts of text
- Can understand and generate human-like text
- Examples: GPT, Gemma, Llama
- Used for question generation in this project

**Prompt Engineering**
- The art of writing instructions for AI models
- Clear, specific prompts get better results
- Example: "Generate 3 questions about this text" vs "Make questions"

**Token**
- A unit of text that AI models process
- Can be a word, part of a word, or punctuation
- Models have token limits (e.g., 512, 1024, 2048 tokens)

### Technical Terms

**API (Application Programming Interface)**
- A way for programs to communicate with each other
- Ollama provides an API to access AI models
- Uses HTTP requests to send and receive data

**JSON (JavaScript Object Notation)**
- A format for storing and exchanging data
- Human-readable and easy for computers to process
- Example: `{"name": "John", "age": 30}`

**Vector**
- A list of numbers representing data
- Embeddings are vectors that represent text
- Can be compared using mathematical operations

**Batch Processing**
- Processing multiple items at once
- More efficient than processing one at a time
- Example: generating embeddings for 10 texts together

## 🐍 Python Concepts Explained

### Object-Oriented Programming

**Classes and Objects**
```python
# Class definition (like a blueprint)
class SimplePDFProcessor:
    def __init__(self):
        self.name = "PDF Processor"
    
    def extract_text(self, file_path):
        return "extracted text"

# Creating an object (instance of the class)
processor = SimplePDFProcessor()
result = processor.extract_text("document.pdf")
```

**Why Use Classes?**
- Organize related code together
- Reuse code with different data
- Make code easier to understand and maintain

### Error Handling

**Try-Except Blocks**
```python
try:
    # Code that might fail
    result = risky_operation()
    print("Success!")
except Exception as e:
    # What to do if it fails
    print(f"Error occurred: {e}")
    result = None
```

**Common Exception Types**
- `FileNotFoundError`: File doesn't exist
- `ImportError`: Can't import a module
- `ValueError`: Invalid value provided
- `KeyError`: Dictionary key doesn't exist

### Data Structures

**Lists**
```python
# Creating and using lists
fruits = ["apple", "banana", "orange"]
fruits.append("grape")  # Add item
print(fruits[0])        # Access first item
print(len(fruits))      # Get length
```

**Dictionaries**
```python
# Creating and using dictionaries
person = {
    "name": "Alice",
    "age": 25,
    "city": "New York"
}
print(person["name"])           # Access value
person["job"] = "Engineer"      # Add new key-value pair
print(person.keys())            # Get all keys
```

**When to Use Each**
- **Lists**: When order matters, you have similar items
- **Dictionaries**: When you need to look up values by name

### File Operations

**Reading Files**
```python
from pathlib import Path

# Using Path objects (recommended)
file_path = Path("data.txt")
if file_path.exists():
    content = file_path.read_text()
    print(content)
```

**Writing Files**
```python
# Write text to file
file_path = Path("output.txt")
file_path.write_text("Hello, World!")

# Write JSON data
import json
data = {"name": "John", "age": 30}
file_path.write_text(json.dumps(data, indent=2))
```

### String Operations

**Common String Methods**
```python
text = "  Hello, World!  "

# Cleaning
cleaned = text.strip()           # Remove whitespace
lowercase = text.lower()         # Convert to lowercase
uppercase = text.upper()         # Convert to uppercase

# Searching
if "Hello" in text:              # Check if substring exists
    print("Found Hello!")

# Splitting and joining
words = text.split(",")          # Split by comma
joined = " ".join(words)         # Join with spaces
```

### List Comprehensions

**Basic Syntax**
```python
# Traditional way
numbers = [1, 2, 3, 4, 5]
squares = []
for num in numbers:
    squares.append(num ** 2)

# List comprehension (more Pythonic)
squares = [num ** 2 for num in numbers]

# With conditions
even_squares = [num ** 2 for num in numbers if num % 2 == 0]
```

### Type Hints

**Basic Type Hints**
```python
def greet(name: str) -> str:
    return f"Hello, {name}!"

def process_numbers(numbers: List[int]) -> Dict[str, int]:
    return {
        "count": len(numbers),
        "sum": sum(numbers)
    }
```

**Why Use Type Hints?**
- Make code easier to understand
- Help catch errors early
- Better IDE support and autocomplete

## 🔧 Common Programming Patterns

### Input Validation

**Always Check Inputs**
```python
def safe_divide(a: float, b: float) -> float:
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b
```

### Progress Tracking

**Show Progress for Long Operations**
```python
items = ["item1", "item2", "item3", "item4", "item5"]
for i, item in enumerate(items, 1):
    print(f"Processing {i}/{len(items)}: {item}")
    # Process item here
```

### Configuration Management

**Use Constants for Settings**
```python
# At the top of your file
CHUNK_SIZE = 512
OVERLAP_SIZE = 50
MAX_RETRIES = 3

# Use them in your code
def chunk_text(text: str) -> List[str]:
    # Use CHUNK_SIZE instead of hardcoded 512
    pass
```

## 🚨 Troubleshooting Guide

### Import Errors

**Problem**: `ModuleNotFoundError: No module named 'fitz'`
**Solution**: 
```bash
pip install PyMuPDF
```

**Problem**: `ModuleNotFoundError: No module named 'pandas'`
**Solution**:
```bash
pip install pandas
```

### Ollama Connection Issues

**Problem**: `Connection refused` when trying to use Ollama
**Solutions**:
1. Make sure Ollama is running: `ollama serve`
2. Check if Ollama is installed: `ollama --version`
3. Test connection: `curl http://localhost:11434/api/tags`

**Problem**: `Model not found`
**Solution**:
```bash
# Install the required models
ollama pull snowflake-arctic-embed2:latest
ollama pull gemma3:1b
```

### File Not Found Errors

**Problem**: `FileNotFoundError: [Errno 2] No such file or directory`
**Solutions**:
1. Check if the file exists: `ls pdfSources/` (Mac/Linux) or `dir pdfSources\` (Windows)
2. Make sure you're in the right directory
3. Use absolute paths if needed: `Path("/full/path/to/file.pdf")`

### Memory Issues

**Problem**: Out of memory errors
**Solutions**:
1. Reduce batch sizes in configuration
2. Process fewer items at once
3. Close other applications to free up RAM
4. Use smaller models if available

### Slow Performance

**Problem**: Everything runs very slowly
**Solutions**:
1. Check if you're using GPU acceleration
2. Reduce the amount of data being processed
3. Use smaller models
4. Close unnecessary applications

## 🎯 Best Practices

### Code Organization

**1. Use Meaningful Names**
```python
# Good
def extract_text_from_pdf(pdf_path: Path) -> str:
    pass

# Bad
def func1(x):
    pass
```

**2. Add Comments**
```python
# Extract text from PDF file
# This function handles multiple pages and formats
def extract_text_from_pdf(pdf_path: Path) -> str:
    # Open the PDF document
    doc = fitz.open(str(pdf_path))
    # ... rest of function
```

**3. Handle Errors Gracefully**
```python
def safe_operation():
    try:
        result = risky_operation()
        return result
    except Exception as e:
        logger.error(f"Operation failed: {e}")
        return None
```

### Testing Your Code

**1. Test with Small Data First**
```python
# Test with a small sample before processing large files
sample_text = "This is a test."
result = chunk_text(sample_text)
print(f"Result: {result}")
```

**2. Check Results**
```python
# Always verify your results make sense
if len(chunks) == 0:
    print("Warning: No chunks generated!")
    
if len(chunks) > 1000:
    print("Warning: Too many chunks generated!")
```

### Performance Tips

**1. Use Appropriate Data Structures**
```python
# For lookups, use dictionaries
word_counts = {"hello": 5, "world": 3}

# For ordered data, use lists
sentences = ["First sentence.", "Second sentence."]
```

**2. Avoid Unnecessary Operations**
```python
# Good: Check condition first
if file_path.exists():
    content = file_path.read_text()

# Bad: Always try to read, then handle error
try:
    content = file_path.read_text()
except FileNotFoundError:
    content = None
```

## 📖 Learning Resources

### Python Basics
- [Python.org Tutorial](https://docs.python.org/3/tutorial/)
- [Real Python](https://realpython.com/) - Excellent tutorials
- [Python for Everybody](https://www.py4e.com/) - Free course

### Data Science
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy User Guide](https://numpy.org/doc/stable/user/)
- [Matplotlib Tutorials](https://matplotlib.org/stable/tutorials/)

### Machine Learning
- [Scikit-learn Tutorials](https://scikit-learn.org/stable/tutorial/)
- [HuggingFace Course](https://huggingface.co/course)
- [Fast.ai Practical Deep Learning](https://course.fast.ai/)

### Testing
- [pytest Documentation](https://docs.pytest.org/)
- [Python Testing with pytest](https://pythontest.com/pytest-book/)

## 🎓 Practice Exercises

### Beginner Exercises

1. **Modify Chunk Sizes**
   - Change the chunk size in the configuration
   - See how it affects the number of chunks generated
   - Try different overlap values

2. **Add Your Own PDF**
   - Find a PDF document online
   - Add it to the `pdfSources/` directory
   - Process it and compare results with the sample

3. **Experiment with Questions**
   - Change the number of questions generated per chunk
   - Try different prompt templates
   - Compare question quality

### Intermediate Exercises

1. **Compare Chunking Strategies**
   - Process the same text with all three chunking methods
   - Analyze which method works best for different types of content
   - Measure processing time and chunk quality

2. **Add Error Handling**
   - Modify the code to handle corrupted PDF files
   - Add retry logic for failed API calls
   - Implement better error messages

3. **Optimize Performance**
   - Measure how long each step takes
   - Try different batch sizes
   - Implement caching for embeddings

### Advanced Exercises

1. **Extend the Pipeline**
   - Add a step to summarize each chunk
   - Implement similarity search between chunks
   - Create a web interface for the pipeline

2. **Add Evaluation Metrics**
   - Measure the quality of generated questions
   - Compare different AI models
   - Implement automated testing

3. **Create a Complete Application**
   - Build a command-line interface
   - Add configuration file support
   - Implement logging and monitoring

## 💡 Tips for Success

1. **Start Small**: Begin with simple modifications before attempting major changes
2. **Read the Code**: Understanding existing code is as important as writing new code
3. **Test Frequently**: Run tests after each change to catch problems early
4. **Ask Questions**: Don't hesitate to ask for help when you're stuck
5. **Experiment**: Try different approaches and see what works best
6. **Document Your Work**: Keep notes on what you learn and discover

## 🆘 Getting Help

If you're stuck:

1. **Check the Error Message**: Read it carefully - it often tells you exactly what's wrong
2. **Search Online**: Many problems have been solved before
3. **Ask Specific Questions**: "My code doesn't work" is less helpful than "I get a FileNotFoundError when trying to read 'document.pdf'"
4. **Provide Context**: Include relevant code, error messages, and what you've already tried
5. **Use the Community**: Stack Overflow, Reddit, and other forums are great resources

Remember: Every programmer gets stuck sometimes. The key is learning how to debug and solve problems systematically!

---

**Happy Coding!** 🎉

This guide should help you understand the concepts and solve common problems. If you have suggestions for improvements or additional topics to cover, please let us know!
