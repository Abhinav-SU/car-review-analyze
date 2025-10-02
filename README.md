# 🚗 Car Review Analysis with ChromaDB and OpenAI

A Python-based system for analyzing car reviews using vector embeddings and AI-powered insights. This project processes automotive review data, stores it in ChromaDB for semantic search, and uses OpenAI's GPT models to generate business insights.

## 🎯 Features

- **Data Processing**: ETL pipeline for car review datasets
- **Vector Storage**: ChromaDB integration for semantic search
- **AI Analysis**: OpenAI GPT-powered review analysis
- **Dual Insights**: Both positive and negative review analysis
- **Scalable**: Batch processing for large datasets

## 📁 Project Structure

```
car-review-analysis/
├── car_data_etl.py          # Data extraction and transformation
├── car_chat_bot.py          # Main analysis application
├── chroma_utils.py          # ChromaDB utility functions
├── main.py                  # Database setup script
├── config.example.json      # Configuration template
├── requirements.txt         # Python dependencies
├── .gitignore              # Git ignore rules
└── data/                   # Data directory (not tracked)
    └── archive/            # CSV review files
```

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd car-review-analysis
```

### 2. Set Up Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure API Keys
```bash
# Copy the config template
cp config.example.json config.json

# Edit config.json and add your OpenAI API key
{
    "openai-secret-key": "your-actual-api-key-here"
}
```

### 4. Prepare Data
Place your car review CSV files in the `data/archive/` directory. Expected CSV format:
- `Review_Date`: Date of review
- `Author_Name`: Reviewer name
- `Vehicle_Title`: Vehicle information (should include year)
- `Review_Title`: Review title
- `Review`: Review content
- `Rating`: Numeric rating

### 5. Run the Analysis

#### Step 1: Build the Database
```bash
python main.py
```

#### Step 2: Run Analysis
```bash
python car_chat_bot.py
```

## 📋 Usage Examples

### Basic Query
```python
from chroma_utils import build_chroma_collection
from car_data_etl import prepare_car_reviews_data

# Process data and build ChromaDB
data = prepare_car_reviews_data("data/archive/reviews.csv")
build_chroma_collection(...)
```

### Custom Analysis
```python
# Query for specific insights
collection.query(
    query_texts=["What do customers say about reliability?"],
    n_results=10,
    where={"Rating": {"$gte": 4}}
)
```

## 🔧 Configuration

### Environment Variables
- `TOKENIZERS_PARALLELISM`: Set to `"false"` to avoid warnings

### ChromaDB Settings
- **Collection Name**: `car_reviews`
- **Embedding Model**: `multi-qa-MiniLM-L6-cos-v1`
- **Distance Function**: `cosine`

### OpenAI Settings
- **Model**: `gpt-3.5-turbo`
- **Temperature**: `0` (deterministic)

## 📊 Output Examples

### Positive Review Analysis
```
==================================================
CUSTOMER SATISFACTION ANALYSIS
==================================================
1. Value: Customers appreciate competitive pricing...
2. Reliability: Dependable vehicles with minimal issues...
3. Service: Excellent customer service experience...
```

### Negative Review Analysis
```
==================================================
POOR REVIEWS ANALYSIS
==================================================
1. Service Issues: Long wait times for repairs...
2. Communication: Poor follow-up on customer concerns...
3. Quality: Recurring mechanical problems...
```

## 🛠️ Development

### Adding New Features
1. Fork the repository
2. Create a feature branch
3. Add your changes
4. Submit a pull request

### Testing
```bash
# Run basic functionality test
python -c "from car_data_etl import prepare_car_reviews_data; print('ETL module works!')"
```

## 📝 Requirements

- Python 3.8+
- OpenAI API key
- CSV data files with car reviews

## 🤝 Contributing

1. Ensure your code follows the existing style
2. Add appropriate documentation
3. Test your changes thoroughly
4. Update README if needed

## 📄 License

This project is open source. Please ensure you comply with data usage terms for any review datasets.

## 🔒 Security Notes

- Never commit `config.json` with real API keys
- Keep your OpenAI API key secure
- Consider rate limiting for production use

## 📞 Support

For issues or questions:
1. Check existing issues in the repository
2. Create a new issue with detailed information
3. Include error messages and system information

---
*Built with Python, ChromaDB, and OpenAI GPT*