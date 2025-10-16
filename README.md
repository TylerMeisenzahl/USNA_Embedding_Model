# USNA Embedding Model Pipeline - Educational Project

Welcome to the USNA Embedding Model Pipeline! This project is designed to teach undergraduate students about building AI systems that can understand and work with text documents. You'll learn how to process PDFs, generate embeddings, and create AI-powered question generation systems.

## 🎯 What You'll Learn

This project demonstrates a complete AI pipeline for document processing:

1. **PDF Processing**: Extract text from PDF documents using PyMuPDF
2. **Text Chunking**: Break long documents into manageable pieces using different strategies
3. **Embedding Generation**: Convert text into numerical vectors that capture meaning
4. **Question Generation**: Use AI models to automatically create questions from text content

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Basic understanding of Python programming
- 4GB+ RAM (8GB+ recommended for AI models)

### Installation

1. **Clone or download this project**
   ```bash
   git clone <repository-url>
   cd USNA_Embedding_Model
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv .venv
   
   # On Windows:
   .venv\Scripts\activate
   
   # On Mac/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   # Install core dependencies
   pip install -r requirements.txt
   
   # Or install manually:
   pip install PyMuPDF pandas numpy requests jupyter
   ```

4. **Set up Ollama** (for AI models)
   ```bash
   # Install Ollama from https://ollama.ai/
   # Then install the required models:
   ollama pull snowflake-arctic-embed2:latest
   ollama pull gemma3:1b
   ```

5. **Start Ollama service**
   ```bash
   ollama serve
   ```

### Running the Project

1. **Open the exploration notebook**
   ```bash
   jupyter notebook exploration_notebook.ipynb
   ```

2. **Run cells in order** - Each cell builds on the previous ones

3. **Add your own PDF** - Place PDF files in the `pdfSources/` directory

## 📁 Project Structure

```
USNA_Embedding_Model/
├── 📓 exploration_notebook.ipynb    # Main interactive tutorial
├── 📄 config.py                     # Configuration settings
├── 🐍 pdf_ingestion_simple.py       # PDF text extraction
├── 🐍 chunking_simple.py            # Text chunking strategies
├── 🐍 embedding_ollama_simple.py    # AI embedding generation
├── 🐍 question_generator_simple.py  # AI question generation
├── 📚 tests/                        # Test files and documentation
│   ├── README.md                    # Testing guide
│   ├── test_pdf_ingestion.py
│   ├── test_chunking_strategies.py
│   └── test_question_generator.py
├── 📁 pdfSources/                   # Input PDF files
│   └── Lora.pdf                     # Sample PDF
├── 📁 data/                         # Processed data
├── 📁 models/                       # AI model cache
└── 📁 results/                      # Output files
```

## 🧠 Key Concepts Explained

### What are Embeddings?
Embeddings are numerical representations of text that capture meaning. Think of them as "translations" of text into numbers that computers can understand and work with.

**Example:**
- Text: "The cat sat on the mat"
- Embedding: [0.1, -0.3, 0.7, 0.2, ...] (hundreds of numbers)

### Why Do We Need Text Chunking?
AI models have limits on how much text they can process at once. Chunking breaks long documents into smaller pieces that fit within these limits.

### How Does Question Generation Work?
AI models can read text and automatically create relevant questions about the content. This is useful for creating quizzes, training data, and educational content.

## 🛠️ Core Components

### 1. PDF Processing (`pdf_ingestion_simple.py`)
- Extracts text from PDF files
- Handles multiple pages and formats
- Provides metadata (page count, word count, etc.)
- Includes error handling for corrupted files

### 2. Text Chunking (`chunking_simple.py`)
Three different strategies:
- **Fixed-length**: Split text into chunks of exactly the same size
- **Semantic**: Split at natural boundaries (paragraphs, sentences)
- **Recursive**: Try multiple break points in order of preference

### 3. Embedding Generation (`embedding_ollama_simple.py`)
- Uses Ollama to access AI models locally
- Converts text chunks into numerical vectors
- Handles batch processing for efficiency
- Includes connection and error handling

### 4. Question Generation (`question_generator_simple.py`)
- Uses AI models to create questions from text
- Demonstrates prompt engineering techniques
- Parses and cleans AI-generated responses
- Handles multiple text chunks efficiently

## 🧪 Testing

The project includes comprehensive tests to ensure everything works correctly:

```bash
# Run all tests
pytest tests/

# Run specific test files
pytest tests/test_pdf_ingestion.py
pytest tests/test_chunking_strategies.py
pytest tests/test_question_generator.py
```

See `tests/README.md` for detailed testing information.

## 📖 Educational Resources

### Python Concepts Covered
- **File I/O**: Reading and writing files
- **HTTP APIs**: Communicating with external services
- **Data Structures**: Lists, dictionaries, and their usage
- **Error Handling**: Making code robust with try-except blocks
- **Object-Oriented Programming**: Classes and methods
- **Text Processing**: Working with strings and text data
- **AI Integration**: Using machine learning models

### Key Libraries Used
- **PyMuPDF**: PDF text extraction
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Requests**: HTTP requests for API communication
- **Ollama**: Local AI model hosting

## 🔧 Configuration

The `config.py` file contains all project settings. Key configurations include:

- **File paths**: Where to find PDFs and store results
- **Model settings**: Which AI models to use
- **Processing parameters**: Chunk sizes, batch sizes, etc.
- **Hardware optimization**: GPU settings for RTX 4090

## 🚨 Troubleshooting

### Common Issues

**Import Errors**
```bash
# Make sure all dependencies are installed
pip install -r requirements.txt
```

**Ollama Connection Issues**
```bash
# Check if Ollama is running
ollama serve

# Test connection
curl http://localhost:11434/api/tags
```

**Model Not Found**
```bash
# Install required models
ollama pull snowflake-arctic-embed2:latest
ollama pull gemma3:1b
```

**PDF Processing Errors**
- Ensure PDF files are not password-protected
- Check that files are not corrupted
- Verify file permissions

### Getting Help

1. **Check the logs**: Look at the output in the notebook cells
2. **Read the documentation**: Each module has extensive comments
3. **Run the tests**: Use `pytest tests/` to verify everything works
4. **Check dependencies**: Make sure all packages are installed

## 🎓 Learning Exercises

### Beginner Level
1. **Modify chunk sizes**: Change the chunk size parameters and see how it affects results
2. **Add your own PDF**: Process a different document and compare results
3. **Experiment with questions**: Try generating different numbers of questions per chunk

### Intermediate Level
1. **Compare chunking strategies**: Analyze which method works best for different types of text
2. **Optimize parameters**: Find the best settings for your specific use case
3. **Add error handling**: Implement additional error checking and recovery

### Advanced Level
1. **Extend the pipeline**: Add new processing steps or output formats
2. **Implement caching**: Store embeddings to avoid regenerating them
3. **Add evaluation metrics**: Measure the quality of generated questions

## 📚 Further Reading

- [PyMuPDF Documentation](https://pymupdf.readthedocs.io/)
- [Pandas User Guide](https://pandas.pydata.org/docs/user_guide/)
- [Ollama Documentation](https://ollama.ai/docs)
- [Python Testing with pytest](https://docs.pytest.org/)
- [Text Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)

## 🤝 Contributing

This is an educational project! Feel free to:
- Add more examples and exercises
- Improve documentation and comments
- Add new features and capabilities
- Report issues and suggest improvements

## 📄 License

This project is designed for educational use. Please respect the licenses of the underlying libraries and models.

## 🙏 Acknowledgments

- **PyMuPDF**: For excellent PDF processing capabilities
- **Ollama**: For making AI models accessible locally
- **HuggingFace**: For pre-trained models and tools
- **USNA**: For supporting this educational initiative

---

**Happy Learning!** 🎉

If you have questions or need help, check the `STUDENT_GUIDE.md` for detailed explanations of concepts and troubleshooting tips.