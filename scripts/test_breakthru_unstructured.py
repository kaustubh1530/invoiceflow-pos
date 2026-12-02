"""
Unstructured Vision diagnostic for the Breakthru extractor.

Purpose:
    Isolate whether the current Breakthru Vision failure is caused by
    Pydantic structured-output parsing (response_format=BreakthruInvoice)
    or by a more fundamental issue with the model's ability to read this
    image under the current request configuration.

What differs from vision_extractor.py:
    - Uses client.chat.completions.create() instead of
      client.beta.chat.completions.parse()
    - No response_format argument
    - No Pydantic model imported or used
    - Prints raw response content to stdout

Everything else is identical to vision_extractor.py:
    - model="gpt-4o-mini"
    - max_completion_tokens=4000
    - detail="low"
    - Exact same system prompt (verbatim)
    - Exact same user prompt (verbatim)
    - Same image path
    - Same base64 encoding approach
    - Same .env loading

Usage (from project root):
    python scripts/test_breakthru_unstructured.py

Interpreting the result:
    finish_reason="stop", readable JSON  → structured-output overhead is the
                                           problem; model can read image fine
    finish_reason="length"              → token budget still the constraint
                                           independent of schema enforcement
    finish_reason="stop", garbled/empty → detail="low" image quality is the
                                           core problem
"""

import base64
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv(override=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "inspection"
    / "breakthru_optimized"
    / "section_1_test.jpg"
)


def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if not api_key:
        print("ERROR: OPENAI_API_KEY was not found. Check your .env file.", file=sys.stderr)
        sys.exit(1)

    if not IMAGE_PATH.exists():
        print(f"ERROR: Invoice image not found:\n  {IMAGE_PATH}", file=sys.stderr)
        sys.exit(1)

    # --- Encode image (identical approach to vision_extractor.py) -----------
    image_bytes = IMAGE_PATH.read_bytes()
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    image_data_url = f"data:image/jpeg;base64,{encoded_image}"

    print(f"Model         : gpt-4o-mini")
    print(f"Detail        : low")
    print(f"Token limit   : 4000")
    print(f"Structured out: none (unstructured diagnostic)")
    print(f"Image         : {IMAGE_PATH}")
    print(f"Image bytes   : {len(image_bytes)}")
    print()

    client = OpenAI(api_key=api_key)

    # --- API call: create() with no response_format -------------------------
    # Prompts copied verbatim from vision_extractor.py. Do not edit.
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_completion_tokens=4000,
            messages=[
                {
                    "role": "system",
                    "content": """
You are a specialist in extracting printed data from Breakthru Beverage invoices.

Extract every visible product row accurately using the supplied structured schema.

EXACT INVOICE COLUMN MAPPING:

1. Cases: On the supplied Breakthru invoice images, the entries visible in the Cases column are handwritten circled annotations. They are NOT printed supplier quantities. Therefore, return null for case_quantity for these rows. Never extract the handwritten circled numbers as quantities. Do not infer case quantities from Btls or BPC.

2. Btls: Extract the printed individual bottle quantity. Map to bottle_quantity. This is the actual quantity of bottles received.

3. Pieces: This column contains the supplier product item number. Map to item_number. Never interpret it as a quantity.

4. Item: This column contains the UPC or barcode. Map to upc_or_barcode. Preserve printed digits exactly.

5. Size: Map to item_size.

6. BPC: Extract bottles per case. Map to bottles_per_case. Never confuse BPC with Btls.

7. Description: Preserve the printed description. Map to product_name.

8. Pricing:
Unit Price -> unit_price
Unit Disc -> unit_discount
Unit Price Net -> net_unit_price
Net Btl -> net_bottle_price
Net Sales -> net_sales

STRICT RULES:

- Read each product row horizontally.
- Keep values aligned with their correct columns.
- Extract printed Cases quantities but ignore handwritten annotations.
- Never confuse Pieces with Btls.
- Never confuse BPC with Btls.
- Never calculate or infer missing values.
- Never replace unreadable values with zero.
- Use null for missing or uncertain values.
- Extract every visible product row.
- Preserve product descriptions and barcode digits.
- Exclude taxes, delivery fees, and non-product charges.
- Never invent information.
""",
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Extract the printed Breakthru invoice data "
                                "from this image. This is page 1 of a "
                                "multi-page invoice."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_data_url,
                                "detail": "low",
                            },
                        },
                    ],
                },
            ],
        )
    except Exception as e:
        print(f"ERROR: API call failed: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)

    choice = response.choices[0]

    print(f"Finish reason : {choice.finish_reason}")
    print(f"Usage         : {response.usage}")
    print()
    print("Response content:")
    print("-" * 60)
    print(choice.message.content)


if __name__ == "__main__":
    main()
