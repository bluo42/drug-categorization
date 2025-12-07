# Product Categorization Tool

This tool uses the OpenAI API to automatically categorize products from `suspected_products.csv` into categories defined in `categories.csv`.

## Project Structure

```
drug-categorization/
├── inputs/
│   ├── categories.csv
│   └── suspected_products.csv
├── outputs/
│   └── categorized_products.csv (generated)
├── categorize_products.py
├── requirements.txt
├── .env (you create this)
└── .env.example
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file in the project root:
```bash
cp .env.example .env
```

3. Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=your-actual-api-key-here
```

4. Place your input files in the `inputs/` folder:
   - `inputs/categories.csv` - Your category definitions
   - `inputs/suspected_products.csv` - Products to categorize

## Usage

Run the categorization script:
```bash
python categorize_products.py
```

The script will:
- Load categories from `inputs/categories.csv`
- Load products from `inputs/suspected_products.csv`
- Use OpenAI API to categorize each product (in batches of 10)
- Output results to `outputs/categorized_products.csv`

## Configuration

You can modify these settings in `categorize_products.py`:
- `BATCH_SIZE`: Number of products per API call (default: 10)
- `MODEL`: OpenAI model to use (default: "gpt-5.1")

## Output

The output file `categorized_products.csv` contains:
- Product: The product name
- Category: The assigned first-level category

## How It Works

The system uses a single, comprehensive prompt that:
1. Provides all first-level categories as valid options
2. Includes the full category tree for context
3. Instructs the model to return only first-level categories
4. Uses JSON response format for structured output
5. Processes products in batches for efficiency
