# Product Categorization Tool

This tool uses the OpenAI API to automatically categorize products from `suspected_products.csv` into categories defined in `categories.csv`.

**Features**:
- 🚀 **Parallel Batch Processing**: Process multiple batches concurrently for faster results
- 📊 **Multi-Model Support**: Compare categorization results across different models
- ⚡ **Efficient Processing**: Smart batching with concurrent API calls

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

Models run sequentially, but **batches within each model run in parallel**.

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

## How It Works

### Multi-Model Processing with Parallel Batches

1. **Load Data**: Categories and products are loaded from CSV files
2. **Model Execution**: Models run sequentially, one at a time
   - For each model:
     - Products are split into batches of size `BATCH_SIZE`
     - **Multiple batches run in parallel** (up to `MAX_BATCH_WORKERS` at once)
     - This significantly speeds up processing for large datasets
   - Thread-safe logging ensures readable output
   - Results are stored separately for each model
3. **Combine Results**: All model results are merged into a single CSV with multiple category columns
4. **Statistics**: Shows category distribution for each model

### Prompt Strategy

Each model receives a comprehensive prompt that:
1. Lists all first-level categories as valid output options
2. Includes the full category tree for context (subcategories help understanding)
3. Instructs the model to return only first-level categories
4. Uses JSON response format for structured, parseable output
5. Processes products in batches for efficiency

### Parallelization Benefits

- **Speed**: Multiple batches process concurrently, dramatically reducing total time
- **Efficiency**: Better utilization of API rate limits with concurrent requests
- **Scalability**: Handle large datasets efficiently (10k+ products)
- **Control**: Adjust `MAX_BATCH_WORKERS` based on your API rate limits

#### Performance Example

For 1000 products with `BATCH_SIZE=20` (50 batches):
- **Sequential**: 50 batches × 2 seconds = ~100 seconds
- **Parallel (10 workers)**: 5 rounds × 2 seconds = ~10 seconds
- **Speedup**: ~10x faster!

### Comparing Results

The multi-column output allows you to:
- Compare categorizations across different models
- Identify model consensus and disagreements
- Evaluate which model performs best for your use case
- Find products where categorization is uncertain (models disagree)
