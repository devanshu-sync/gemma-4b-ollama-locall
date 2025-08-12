import langextract as lx
import requests
import pandas as pd
import time

prompt_description = """
You are an expert OCR advertisement extractor with deep knowledge of cleaning and interpreting noisy text. 
Your task is to accurately identify and extract structured details from raw, unstructured, and possibly OCR-corrupted advertisement text.
You first thinks about the reasoning process and Rules and then provides the user with the extract structured advertisement details from raw OCR ad text.
Brand: The name of the company or platform responsible for promoting the advertisement.
- If the brand and advertiser differ (e.g., the platform is hosting but not promoting), prioritize the actual advertiser—the entity whose product or service is being marketed.
- Ignore platform names like Google, YouTube, Instagram, etc., unless they are the actual advertiser of the content.
- Focus on recognizable business or service names that the ad is trying to highlight or sell..
Product: The core offering, item, service, or experience that is being promoted in the advertisement.
- This could be a specific item (e.g., "Face Cream"), a service (e.g., "Matrimony App"), or a campaign (e.g., "Flat 50% Dining Offer").
- Avoid generic labels like "App" or "Website" unless the full product name is not discernible.
- Focus on the user benefit or feature the ad is promoting—what the user is expected to install, buy, or use.
- If multiple services are mentioned, prioritize the one most prominently associated with the brand.
Category: Type of content, e.g., Entertainment, E-commerce, Gaming, Education,"Books & Literature" etc.

reasoning:
1. First, let's understand what the question is asking
2. Break down the textual components
3. Apply relevant rules
4. Calculate step by step
5. Verify the result

Rules:
- Identify likely OCR-induced spelling errors using contextual clues, common word patterns, and known brand/product dictionaries.
- Prioritize text near 'Sponsored' or 'Visit site'
- Ignore brand names or product mentions that are not directly associated with "Sponsored", "Visit site", or ad-style call-to-actions.
- Do not confuse video/music content unless it's the ad product.
- Focus ONLY on content that is clearly sponsored or promotional in nature.
- Ignore personal content, unrelated hashtags, video titles, shorts, comments, timestamps,skip button like “advertiser”, “Skip”, “FREE”, “Google Play”, or any UI-related term in the brand.
- Ignore user handles (e.g., @name), search context, and Shorts UI text.
- Do not extract instructions or verbs as brand/product names.
- avoid generic or placeholder terms
- Do not confuse embedded videos or music tracks with ad products.
- Links to Facebook, YouTube, or redirect platforms aren’t necessarily the advertiser.
- Prefer the first sponsored item with a clear brand/product reference.
- If multiple brands are mentioned, choose the most prominent near “Sponsored”.
- Do NOT select common person names, generic words, or unrelated text as Brand.
- Do NOT use any generic phrases or marketing call-to-actions such as:
"buy now", "read novel", "download app", "get started", "click here",
"install now", "watch video", "sign up", "shop now", or similar.
- Only return clean, single-word brand names commonly known or appearing clearly alongside “Sponsored”, “Visit site”, or “Install”.
- If brand appears repeatedly, choose the first clean capitalized word after “Sponsored” or “Visit site”.
- Use categories like “Food Delivery”, “Photo Editing”, “Music Streaming”,"Health", "Finance", "Food & Beverage", "Tech", "App", "Gaming",
    "Education", "Entertainment", "Travel", "Real Estate", "E-commerce", "Streaming Services",
    "Home Appliances", "Beauty & Personal Care", "Insurance", "Investment" etc., instead of vague terms.

"""

# ✅ Strong Examples
examples = [
    lx.data.ExampleData(
        text="""Visit advertiser
        redBus
        Kya! Meeting kal hai?
        Sponsored X Sponsored
        redBus Book Bus, Train Tickets redBus
        Tickets
        redBus - Bus, Ferry, Train, IRCTC Auth. Partner
        Google Play FREE
        Up to 2500.00 off On Bus Tickets
        redeem Tap to RED500
        Learn Install more
        BUS & TRAIN TRAVEL MADE SAFE AND EASY
        Best Tickets Ticket Deals""",
        extractions=[
            lx.data.Extraction(
                extraction_class="ad_info",
                extraction_text="Ad",
                attributes={"brand": "redBus", "product": "Bus, Train & Ferry Ticket Booking", "category": "Travel"}
            )
        ]
    ),
    lx.data.ExampleData(
        text="""Sponsored
        Angel One: Stocks, Mutual Fund
        Angel One - Stock Market, Demat Account & L..
        Google Play FREE Install
        Learn more
        4.3 ★ 82M+ Finance Downloads Category
        1.5M reviews
        Swift For Investors & Traders Get Ease of Use & Paperless KYC
        Home News Stocks F&O Mutual Funds Loans
        Open Free* Demat Account within Minutes""",
        extractions=[
            lx.data.Extraction(
                extraction_class="ad_info",
                extraction_text="Ad",
                attributes={"brand": "Angel One", "product": "Demat Account & Stock Trading App", "category": "Finance"}
            )
        ]
    ),
    lx.data.ExampleData(
        text="""Sponsored Canva Create stunning birthday cards! 
        Visit advertiser Canva.com
        Custom Card Maker | Free Templates
        Design cards for any occasion - birthdays, weddings, corporate events.
        Install now via Google Play FREE
        Canva - Design Anything. Anytime.""",
        extractions=[
            lx.data.Extraction(
                extraction_class="ad_info",
                extraction_text="Ad",
                attributes={"brand": "Canva", "product": "Custom Card Design Tool", "category": "Design & Creativity"}
            )
        ]
    ),
    lx.data.ExampleData(
        text="""Sponsored Filmora: AI Video Editor & Maker 2025 Wondershare Filmora
        Install Filmora now for free video editing tools with AI effects.
        Includes music library, transitions, 4K export support.
        Sponsored 4.4★ FREE Limited Time Offer
        Create cinematic content in minutes with AI automation features!""",
        extractions=[
            lx.data.Extraction(
                extraction_class="ad_info",
                extraction_text="Ad",
                attributes={"brand": "Filmora", "product": "AI Video Editing Software", "category": "Technology"}
            )
        ]
    )
]




input_csv = r"C:\Users\91761\OneDrive\Desktop\sync_media_project\ollama_runpod\input.csv" 
output_csv = r"C:\Users\91761\OneDrive\Desktop\sync_media_project\ollama_runpod\output.csv" 
text_column = "Raw Text"  

# ✅ Load Input CSV
df = pd.read_csv(input_csv)
extracted_data = []
for idx, row in df.iterrows():
    input_text = row[text_column]
    start_time = time.time() 

    try:
        # Run extraction
        result = lx.extract(
    text_or_documents=input_text,
    prompt_description=prompt_description,
    examples=examples,
    language_model_type=lx.inference.OllamaLanguageModel,
    model_id="gemma3:4b",  # or any Ollama model
    model_url="http://localhost:11434",
    fence_output=False,
    use_schema_constraints=False
)

        # Parse output safely
        if result.extractions:
            attributes = result.extractions[0].attributes
            brand = attributes.get("brand", "")
            product = attributes.get("product", "")
            category = attributes.get("category", "")
        else:
            brand = product = category = ""

    except Exception as e:
        print(f"Error on row {idx}: {e}")
        brand = product = category = ""
    end_time = time.time()  # ⏳ End timer
    execution_time = round(end_time - start_time, 3)
    # Append to result list
    extracted_data.append({
        "Raw Text": input_text,
        "brand": brand,
        "product": product,
        "category": category,
        "execution_time_sec": execution_time
    })

# ✅ Create DataFrame and Save
output_df = pd.DataFrame(extracted_data)
output_df.to_csv(output_csv, index=False)

print(f" Extraction completed. Output saved to {output_csv}")

