import csv
import os
from pathlib import Path
from openai import OpenAI
import json
from typing import List, Dict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Configuration
BATCH_SIZE = 10  # Number of products to process per API call
MODEL = "gpt-5.1"  # or "gpt-4o" for better accuracy

# Paths
INPUTS_DIR = Path("inputs")
OUTPUTS_DIR = Path("outputs")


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
                products.append(row)

    return products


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
2. Determine which first-level category best matches the product
3. Return ONLY the first-level category name (the part before the first semicolon)
4. If uncertain, use your best judgment based on the product name and description
5. If a product clearly doesn't fit any category, use "Other preparations"

IMPORTANT: Your response must be a valid JSON object with product names as keys and first-level categories as values."""

    return prompt


def categorize_batch(products_batch: List[Dict[str, str]], prompt: str) -> Dict[str, str]:
    """
    Categorize a batch of products using OpenAI API.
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
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_message}
            ],
            response_format={"type": "json_object"},
            temperature=0.3  # Lower temperature for more consistent categorization
        )

        # Parse the response
        categorizations = json.loads(response.choices[0].message.content)
        return categorizations

    except Exception as e:
        print(f"Error categorizing batch: {e}")
        # Return empty dict for failed products
        return {p['Product']: "Error - needs manual review" for p in products_batch}


def main():
    """Main function to categorize all products."""
    print("Starting product categorization...")

    # Ensure outputs directory exists
    OUTPUTS_DIR.mkdir(exist_ok=True)

    # Load categories
    print("Loading categories...")
    categories_file = INPUTS_DIR / 'categories.csv'
    first_level_categories, category_tree = load_categories(categories_file)
    print(f"Found {len(first_level_categories)} first-level categories")

    # Load products
    print("Loading products...")
    products_file = INPUTS_DIR / 'suspected_products.csv'
    products = load_products(products_file)
    print(f"Found {len(products)} products to categorize")

    # Create the system prompt
    system_prompt = create_categorization_prompt(first_level_categories, category_tree)

    # Process products in batches
    categorized_products = []
    total_batches = (len(products) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in range(0, len(products), BATCH_SIZE):
        batch = products[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1

        print(f"Processing batch {batch_num}/{total_batches} ({len(batch)} products)...")

        # Get categorizations for this batch
        categorizations = categorize_batch(batch, system_prompt)

        # Update products with categories
        for product in batch:
            product_name = product['Product']
            category = categorizations.get(product_name, "Other preparations")

            categorized_products.append({
                'Product': product_name,
                'Category': category
            })

    # Write results to CSV
    output_file = OUTPUTS_DIR / 'categorized_products.csv'
    print(f"Writing results to {output_file}...")
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['Product', 'Category']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(categorized_products)

    print(f"Categorization complete! {len(categorized_products)} products categorized.")
    print(f"Results saved to {output_file}")

    # Print category distribution
    category_counts = {}
    for p in categorized_products:
        cat = p['Category']
        category_counts[cat] = category_counts.get(cat, 0) + 1

    print("\nCategory distribution:")
    for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cat}: {count}")


if __name__ == "__main__":
    main()
