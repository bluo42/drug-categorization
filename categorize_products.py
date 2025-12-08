import csv
import os
import time
import random
from functools import wraps
from pathlib import Path
from openai import OpenAI
import anthropic
from google import genai
from google.genai import types as google_types
import json
from typing import List, Dict, Optional, Tuple, Callable, TypeVar
from dataclasses import dataclass
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from enum import Enum

T = TypeVar('T')

# Load environment variables from .env file
load_dotenv()

# Initialize API clients
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
google_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Paths
INPUTS_DIR = Path("inputs")
OUTPUTS_DIR = Path("outputs")

# Configuration
BATCH_SIZE = 20  # Number of products to process per API call
MAX_BATCH_WORKERS = 10  # Maximum number of parallel batch executions

# Thread-safe print lock
print_lock = threading.Lock()


class APIProvider(Enum):
    """Supported API providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a model to use for categorization."""
    name: str  # Display name and column suffix
    model: str  # Model identifier for API
    provider: APIProvider  # Which API provider to use
    temperature: float = 0.3  # Temperature for sampling
    tools: Optional[Tuple[Dict, ...]] = None  # Optional tools (e.g., web_search)

    def get_column_name(self) -> str:
        """Get the CSV column name for this model's results."""
        return f"Category_{self.name.replace('-', '_').replace('.', '_')}"


# =============================================================================
# MODEL CONFIGURATIONS
# =============================================================================

MODEL_CONFIGS = [
    # OpenAI models
    ModelConfig(
        name="gpt-5.1",
        model="gpt-5.1",
        provider=APIProvider.OPENAI,
        temperature=0.3
    ),
    ModelConfig(
        name="gpt-5.1-websearch",
        model="gpt-5.1",
        provider=APIProvider.OPENAI,
        temperature=0.3,
        tools=({"type": "web_search"},)
    ),
    # Anthropic/Claude models
    ModelConfig(
        name="claude-sonnet-4-5",
        model="claude-sonnet-4-5-20250929",
        provider=APIProvider.ANTHROPIC,
        temperature=0.3
    ),
    ModelConfig(
        name="claude-sonnet-4-5-websearch",
        model="claude-sonnet-4-5-20250929",
        provider=APIProvider.ANTHROPIC,
        temperature=0.3,
        tools=({"type": "web_search_20250305", "name": "web_search", "max_uses": 5},)
    ),
    # Google/Gemini models
    ModelConfig(
        name="gemini-2.5-pro",
        model="gemini-2.5-pro",
        provider=APIProvider.GOOGLE,
        temperature=0.3
    ),
    ModelConfig(
        name="gemini-2.5-pro-websearch",
        model="gemini-2.5-pro",
        provider=APIProvider.GOOGLE,
        temperature=0.3,
        tools=({"type": "google_search"},)
    ),
]


# =============================================================================
# RETRY LOGIC
# =============================================================================

def retry_with_backoff(
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 60.0
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    Decorator that retries a function with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts (default: 5)
        base_delay: Initial delay in seconds (default: 1.0)
        max_delay: Maximum delay cap in seconds (default: 60.0)

    Retry delays: 1s, 2s, 4s, 8s, 16s (with jitter)
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e

                    if attempt < max_retries:
                        # Calculate delay with exponential backoff
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        # Add jitter (0-10% of delay) to prevent thundering herd
                        jitter = random.uniform(0, delay * 0.1)
                        total_delay = delay + jitter

                        with print_lock:
                            print(f"    Retry {attempt + 1}/{max_retries} in {total_delay:.1f}s - {type(e).__name__}: {str(e)[:100]}")

                        time.sleep(total_delay)

            # All retries exhausted, raise the last exception
            raise last_exception

        return wrapper
    return decorator


# =============================================================================
# API WRAPPERS
# =============================================================================

@retry_with_backoff(max_retries=5, base_delay=1.0)
def call_openai_api(
    model: str,
    instructions: str,
    user_message: str,
    temperature: float,
    tools: Optional[List[Dict]] = None
) -> str:
    """
    Call OpenAI Responses API and return the text output.

    Args:
        model: Model identifier (e.g., "gpt-5.1")
        instructions: System instructions
        user_message: User input message
        temperature: Sampling temperature
        tools: Optional list of tools (e.g., web_search)

    Returns:
        Raw text output from the model
    """
    kwargs = {
        "model": model,
        "instructions": instructions,
        "input": user_message,
        "temperature": temperature
    }

    # web_search cannot be used with JSON mode in OpenAI
    if tools:
        kwargs["tools"] = tools
    else:
        kwargs["text"] = {"format": {"type": "json_object"}}

    response = openai_client.responses.create(**kwargs)
    return response.output_text


@retry_with_backoff(max_retries=5, base_delay=1.0)
def call_anthropic_api(
    model: str,
    system: str,
    user_message: str,
    temperature: float,
    tools: Optional[List[Dict]] = None
) -> str:
    """
    Call Anthropic Messages API and return the text output.

    Args:
        model: Model identifier (e.g., "claude-sonnet-4-5-20250929")
        system: System prompt
        user_message: User input message
        temperature: Sampling temperature
        tools: Optional list of tools (e.g., web_search)

    Returns:
        Raw text output from the model
    """
    kwargs = {
        "model": model,
        "max_tokens": 4096,
        "system": system,
        "messages": [{"role": "user", "content": user_message}],
        "temperature": temperature
    }

    if tools:
        kwargs["tools"] = tools

    response = anthropic_client.messages.create(**kwargs)

    # Extract text from response content blocks
    text_parts = []
    for block in response.content:
        if hasattr(block, 'text'):
            text_parts.append(block.text)

    return "\n".join(text_parts)


@retry_with_backoff(max_retries=5, base_delay=1.0)
def call_google_api(
    model: str,
    system_instruction: str,
    user_message: str,
    temperature: float,
    tools: Optional[List[Dict]] = None
) -> str:
    """
    Call Google Gemini API and return the text output.

    Args:
        model: Model identifier (e.g., "gemini-2.5-flash")
        system_instruction: System instruction prompt
        user_message: User input message
        temperature: Sampling temperature
        tools: Optional list of tools (e.g., google_search)

    Returns:
        Raw text output from the model
    """
    # Build config
    config_kwargs = {
        "system_instruction": system_instruction,
        "temperature": temperature
    }

    # Add Google Search tool if specified
    if tools:
        has_google_search = any(
            t.get("type", "").startswith("google_search") for t in tools
        )
        if has_google_search:
            config_kwargs["tools"] = [
                google_types.Tool(google_search=google_types.GoogleSearch())
            ]

    config = google_types.GenerateContentConfig(**config_kwargs)

    response = google_client.models.generate_content(
        model=model,
        contents=user_message,
        config=config
    )

    return response.text


def call_api(
    model_config: ModelConfig,
    instructions: str,
    user_message: str
) -> str:
    """
    Unified API caller that routes to the appropriate provider.

    Args:
        model_config: Model configuration including provider
        instructions: System instructions/prompt
        user_message: User input message

    Returns:
        Raw text output from the model
    """
    # Check if web_search is enabled
    has_web_search = model_config.tools and any(
        t.get("type", "").startswith("web_search") or
        t.get("type", "").startswith("google_search")
        for t in model_config.tools
    )

    # Add web search directive if enabled
    final_instructions = instructions
    if has_web_search:
        final_instructions += """

WEB SEARCH REQUIREMENT:
You MUST use the web search tool to research products before categorizing them. For each batch of products:
1. Search for information about unfamiliar or ambiguous product names
2. Use search results to determine the correct product type and category
3. Do NOT skip web search - accurate categorization depends on understanding what each product is
4. After researching, provide your categorization as a JSON object."""

    tools = list(model_config.tools) if model_config.tools else None

    if model_config.provider == APIProvider.OPENAI:
        return call_openai_api(
            model=model_config.model,
            instructions=final_instructions,
            user_message=user_message,
            temperature=model_config.temperature,
            tools=tools
        )
    elif model_config.provider == APIProvider.ANTHROPIC:
        return call_anthropic_api(
            model=model_config.model,
            system=final_instructions,
            user_message=user_message,
            temperature=model_config.temperature,
            tools=tools
        )
    elif model_config.provider == APIProvider.GOOGLE:
        return call_google_api(
            model=model_config.model,
            system_instruction=final_instructions,
            user_message=user_message,
            temperature=model_config.temperature,
            tools=tools
        )
    else:
        raise ValueError(f"Unknown provider: {model_config.provider}")


def extract_json_from_response(text: str) -> Dict:
    """
    Extract JSON from response text, handling markdown code blocks.

    Args:
        text: Raw text that may contain JSON in code blocks

    Returns:
        Parsed JSON as a dictionary
    """
    # Handle markdown code blocks
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()

    return json.loads(text)


# =============================================================================
# DATA LOADING
# =============================================================================

def load_categories(categories_file: str) -> tuple[List[str], str]:
    """
    Load categories from CSV and extract first-level categories.
    Returns: (list of first-level categories, formatted category tree string)
    """
    categories = []
    first_level_categories = set()

    with open(categories_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header

        for row in reader:
            if row and row[0].strip():
                categories.append(row[0])
                # Extract first-level category (before first semicolon)
                first_level = row[0].split(';')[0]
                first_level_categories.add(first_level)

    # Create formatted category tree for the prompt
    category_tree = '\n'.join([f"- {cat}" for cat in categories])
    first_level_list = sorted(list(first_level_categories))

    return first_level_list, category_tree


def load_products(products_file: str) -> List[Dict[str, str]]:
    """Load products from CSV."""
    products = []

    with open(products_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('Product', '').strip():
                # Clean leading/trailing spaces from all fields
                cleaned_row = {key: value.strip() if isinstance(value, str) else value
                               for key, value in row.items()}
                products.append(cleaned_row)

    return products


# =============================================================================
# CATEGORIZATION LOGIC
# =============================================================================

def create_categorization_prompt(first_level_categories: List[str], category_tree: str) -> str:
    """
    Create a comprehensive prompt for product categorization.
    """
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

    return prompt


def categorize_batch(
    products_batch: List[Dict[str, str]],
    prompt: str,
    model_config: ModelConfig
) -> Dict[str, str]:
    """
    Categorize a batch of products using the specified model configuration.
    Returns a dictionary mapping product names to categories.
    """
    # Create the product list for this batch
    product_names = [p['Product'] for p in products_batch]

    # User message with the specific products to categorize
    user_message = f"""Categorize the following products. Return a JSON object where keys are product names and values are the first-level category names:

Products to categorize:
{chr(10).join([f'{i+1}. {name}' for i, name in enumerate(product_names)])}

Remember: Return ONLY the first-level category (before the first semicolon) for each product."""

    try:
        # Call the unified API wrapper
        output_text = call_api(model_config, prompt, user_message)

        # Parse the response
        categorizations = extract_json_from_response(output_text)
        return categorizations

    except Exception as e:
        with print_lock:
            print(f"Error categorizing batch with {model_config.name}: {e}")
        # Return error placeholder for failed products
        return {p['Product']: "Error - needs manual review" for p in products_batch}


def categorize_with_model(
    products: List[Dict[str, str]],
    first_level_categories: List[str],
    category_tree: str,
    model_config: ModelConfig
) -> Dict[str, str]:
    """
    Categorize all products using a specific model configuration with parallel batch processing.
    Returns a dictionary mapping product names to categories.
    """
    with print_lock:
        print(f"\n{'='*60}")
        print(f"[{model_config.name}] Starting categorization")
        print(f"  Provider: {model_config.provider.value}")
        print(f"  Model: {model_config.model}")
        print(f"  Temperature: {model_config.temperature}")
        print(f"  Tools: {model_config.tools if model_config.tools else 'None'}")
        print(f"{'='*60}")

    # Create the system prompt for this model
    system_prompt = create_categorization_prompt(
        first_level_categories,
        category_tree
    )

    # Prepare batches
    batches = []
    total_batches = (len(products) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in range(0, len(products), BATCH_SIZE):
        batch = products[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        batches.append((batch, batch_num))

    # Process batches in parallel
    all_categorizations = {}
    completed_batches = 0

    with ThreadPoolExecutor(max_workers=MAX_BATCH_WORKERS) as executor:
        # Submit all batch tasks
        future_to_batch = {
            executor.submit(categorize_batch, batch, system_prompt, model_config): batch_num
            for batch, batch_num in batches
        }

        # Collect results as they complete
        for future in as_completed(future_to_batch):
            batch_num = future_to_batch[future]
            try:
                categorizations = future.result()
                all_categorizations.update(categorizations)
                completed_batches += 1

                with print_lock:
                    print(f"  [{model_config.name}] Batch {batch_num}/{total_batches} ({completed_batches}/{total_batches} complete)")
            except Exception as e:
                with print_lock:
                    print(f"  [{model_config.name}] Batch {batch_num} ERROR: {e}")

    with print_lock:
        print(f"[{model_config.name}] Completed all {total_batches} batches!")

    return all_categorizations


# =============================================================================
# RESULTS SAVING
# =============================================================================

def save_model_results_to_csv(
    products: List[Dict[str, str]],
    model_config: ModelConfig,
    categorizations: Dict[str, str],
    output_dir: Path
) -> Path:
    """
    Save a single model's results to its own CSV file.

    Args:
        products: List of product dictionaries
        model_config: The model configuration
        categorizations: Dict mapping product names to categories
        output_dir: Directory to save the file

    Returns:
        Path to the saved file
    """
    # Create filename from model name
    filename = f"categorized_{model_config.name.replace('-', '_').replace('.', '_')}.csv"
    output_file = output_dir / filename

    rows = []
    for product in products:
        product_name = product['Product']
        category = categorizations.get(product_name, "")
        rows.append({
            'Product': product_name,
            'Category': category
        })

    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['Product', 'Category'])
        writer.writeheader()
        writer.writerows(rows)

    return output_file


def save_combined_results_to_csv(
    products: List[Dict[str, str]],
    model_results: Dict[str, Dict[str, str]],
    output_file: Path
) -> None:
    """
    Save all model results to a single combined CSV file.
    """
    combined_results = []
    for product in products:
        product_name = product['Product']
        row = {'Product': product_name}

        # Add category from each model (empty string if not yet processed)
        for model_config in MODEL_CONFIGS:
            col_name = model_config.get_column_name()
            if model_config.name in model_results:
                category = model_results[model_config.name].get(product_name, "")
            else:
                category = ""
            row[col_name] = category

        combined_results.append(row)

    # Create fieldnames: Product + all model category columns
    fieldnames = ['Product'] + [mc.get_column_name() for mc in MODEL_CONFIGS]

    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined_results)


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main function to categorize all products with multiple models."""
    print("Starting multi-model product categorization...")
    print(f"Number of models configured: {len(MODEL_CONFIGS)}")
    print(f"Parallelization settings:")
    print(f"  - Batch parallelism: {MAX_BATCH_WORKERS} batches can run simultaneously")
    print(f"  - Batch size: {BATCH_SIZE} products per batch")

    # Ensure outputs directory exists
    OUTPUTS_DIR.mkdir(exist_ok=True)

    # Load categories
    print("\nLoading categories...")
    categories_file = INPUTS_DIR / 'categories.csv'
    first_level_categories, category_tree = load_categories(categories_file)
    print(f"Found {len(first_level_categories)} first-level categories")

    # Load products
    print("Loading products...")
    products_file = INPUTS_DIR / 'suspected_products.csv'
    products = load_products(products_file)
    print(f"Found {len(products)} products to categorize")

    # Store results for each model
    model_results = {}

    # Process each model configuration sequentially (batches are parallelized within each model)
    print(f"\n{'='*60}")
    print("Starting model execution...")
    print(f"{'='*60}")

    for i, model_config in enumerate(MODEL_CONFIGS):
        try:
            categorizations = categorize_with_model(
                products,
                first_level_categories,
                category_tree,
                model_config
            )
            model_results[model_config.name] = categorizations
        except Exception as e:
            with print_lock:
                print(f"[{model_config.name}] ERROR: {e}")
            model_results[model_config.name] = {}
            categorizations = {}

        # Save this model's results to its own CSV file
        model_output_file = save_model_results_to_csv(
            products, model_config, categorizations, OUTPUTS_DIR
        )
        with print_lock:
            print(f"[{model_config.name}] Results saved to {model_output_file} ({i + 1}/{len(MODEL_CONFIGS)} models complete)")

    # Save combined results at the end
    combined_output_file = OUTPUTS_DIR / 'categorized_products_combined.csv'
    save_combined_results_to_csv(products, model_results, combined_output_file)

    # Final summary
    print(f"\n{'='*60}")
    print("All models complete!")
    print(f"{'='*60}")
    print(f"Categorization complete! {len(products)} products categorized with {len(MODEL_CONFIGS)} models.")
    print(f"Individual results saved to {OUTPUTS_DIR}/categorized_<model_name>.csv")
    print(f"Combined results saved to {combined_output_file}")

    # Print category distribution for each model
    for model_config in MODEL_CONFIGS:
        col_name = model_config.get_column_name()
        category_counts = {}

        if model_config.name in model_results:
            for product_name, category in model_results[model_config.name].items():
                category_counts[category] = category_counts.get(category, 0) + 1

        print(f"\n{model_config.name} - Category distribution:")
        for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {cat}: {count}")


if __name__ == "__main__":
    main()
