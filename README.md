# Product Categorization Tool

This tool uses various LLM API to automatically categorize products from `suspected_products.csv` into categories defined in `categories.csv`.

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
- For each model, **process batches in parallel** for faster categorization
- Output results to `outputs/categorized_products.csv` with separate columns for each model

## Configuration

### Model Configurations

The tool supports multiple model configurations for comparison. Edit the `MODEL_CONFIGS` list in `categorize_products.py`:

```python
MODEL_CONFIGS = [
    ModelConfig(
        name="gpt-5.1",              # Column name suffix
        model="gpt-5.1",              # API model name
        temperature=0.3               # Sampling temperature
    ),
    # Add more models for comparison
]
```

### Adding New Models

To add a new model, simply add another `ModelConfig` to the list:

```python
ModelConfig(
    name="gpt-4o",
    model="gpt-4o",
    temperature=0.3
),
```

### Other Settings

- `BATCH_SIZE`: Number of products per API call (default: 20)
- `MAX_BATCH_WORKERS`: Maximum number of parallel batch executions (default: 10)

## Output

The output file `outputs/categorized_products.csv` contains:
- `Product`: The product name
- `Category_<model_name>`: Category assigned by each model (one column per model)

Example columns with two models configured:
- `Product`
- `Category_gpt_5_1`
- `Category_gpt_4o`

### Prompt used 
```
prompt = f"""You are a product categorization expert. Your task is to categorize cosmetic and personal care products into one of the following first-level categories:

FIRST-LEVEL CATEGORIES (these are your ONLY valid output options):
{chr(10).join([f'- {cat}' for cat in first_level_categories])}

FULL CATEGORY TREE (for context - subcategories help you understand each category better):
{category_tree}

INSTRUCTIONS:
1. Read each product name carefully
2. Determine which first-level category best matches the product.
3. Return ONLY the first-level category name and nothing else.
4. If uncertain, use your best judgment based on the product name and description
5. If a product clearly doesn't fit any category, use "Other preparations"

IMPORTANT: Your response must be a valid JSON object with product names as keys and first-level categories as values."""
```