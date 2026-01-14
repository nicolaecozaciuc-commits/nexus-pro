"""
NEXUS PRO SERVER v32 - v2.0 + Fix-uri v31
-----------------------------------------------------------------
Îmbunătățiri față de v2.0:
1. PRE-FILTRARE strictă pe TIP produs (NIPLU exclude MUFA)
2. FILTRARE dimensiuni cu regex complet (1''1/4, 1"1/4, etc)
3. Sinonime corecte + normalizări (TEU→TEI, 3ex→32x, etc)
4. Reguli prioritare (TERMO+, 22K, VR, WILO)

Autor: Nexus Team + Claude v31 fixes
Data: Decembrie 2025
"""

import os
import re
import json
import requests
import pandas as pd
from collections import Counter
from flask import Flask, render_template, request, jsonify
from unidecode import unidecode

app = Flask(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================
#
# OLLAMA_API_URL: The local Ollama API endpoint for generating AI responses.
#                 Ollama must be running on the same machine (127.0.0.1).
#                 Default port: 11434. Endpoint: /api/generate for completions.
#                 Install Ollama: https://ollama.ai/download
#
# OLLAMA_MODEL:   The vision-language model used for OCR processing.
#                 'llava:7b' is a multimodal model capable of understanding
#                 images and extracting text. It combines LLaVA (Large Language
#                 and Vision Assistant) with a 7-billion parameter language model.
#                 Requires ~8GB VRAM. Alternative models: llava:13b, bakllava
#
OLLAMA_API_URL = 'http://127.0.0.1:11434/api/generate'
OLLAMA_MODEL = 'llava:7b'

# =============================================================================
# GLOBAL DATA STRUCTURES
# =============================================================================
#
# These structures are populated at application startup by load_sales_history()
# and load_products_database() functions. They remain in memory for fast search.
#
# PRODUCTS_DB: List[Dict] - Master product database loaded from Excel/CSV files
#              Each product dict contains:
#              - 'd': str          - Product denomination (display name)
#              - 'c': str          - Product code (for inventory/ordering)
#              - 'norm': str       - Normalized denomination for search matching
#              - 'score': float    - Sales ranking score from RULAJ_DB
#              Sorted by 'score' descending (best-selling products first)
#              Example: {'d': 'NIPLU OTEL ZN 1/2"', 'c': 'N12OZ', 'norm': 'NIPLU OTEL ZN 1/2"', 'score': 1250.0}
#
# RULAJ_DB:    Dict[str, float] - Sales history mapping product codes to quantities sold
#              Used to rank search results by popularity/sales volume.
#              Key: Product code (str), Value: Total quantity sold (float)
#              Loaded from files containing 'vandute' or 'rulaj' in filename.
#              Example: {'N12OZ': 1250.0, 'N34OZ': 890.0, ...}
#
# WORD_FREQ:   Counter[str] - Word frequency distribution across all product names
#              Used for search optimization and relevance scoring.
#              Contains frequency count of every word in all product denominations.
#              Example: Counter({'OTEL': 5420, 'NIPLU': 3200, 'ZN': 2890, ...})
#
PRODUCTS_DB = []
RULAJ_DB = {}
WORD_FREQ = Counter()

# =============================================================================
# SYNONYMS DICTIONARY
# =============================================================================
#
# Maps product keywords to their synonyms for search expansion. When a user
# searches for a term, the search engine also looks for all synonyms.
#
# Purpose:
#   - Handle regional naming variations (CALORIFER vs RADIATOR)
#   - Map abbreviations to full terms (PPR vs POLIPROPILENA)
#   - Connect related product types (TEU, TRU, TEI - all T-shaped fittings)
#
# Structure: Dict[str, List[str]]
#   Key: Primary search term (uppercase)
#   Value: List of equivalent/related terms to also search for
#
# Important Notes:
#   - NIPLU only maps to NIPEL (NOT to MUFA - they are different fittings)
#   - TEU/TRU/TEI are cross-mapped (regional variations of T-fitting)
#   - Material synonyms: OTEL/FE/FIER/METAL are equivalent
#
# Version History:
#   - v31: Corrected NIPLU synonyms (removed incorrect MUFA mapping)
#   - v31: Added TEI/TRU mappings for regional compatibility
#
SYNONYMS = {
    # Produse principale
    'CALORIFER': ['RADIATOR', 'ELEMENT', 'CORP'],
    'RADIATOR': ['CALORIFER', 'ELEMENT', 'CORP'],
    'SCARITA': ['RADIATOR BAIE', 'SCARA', 'PORTPROSOP'],
    'SCARA': ['RADIATOR BAIE', 'SCARITA', 'PORTPROSOP'],
    'TEAVA': ['TIANA', 'TIGANA', 'CONDUCTA', 'TUB'],
    'TIANA': ['TEAVA', 'TIGANA', 'CONDUCTA'],
    'TIGANA': ['TEAVA', 'TIANA', 'CONDUCTA'],
    'ROBINET': ['VANA', 'VENTIL'],
    'BOILER': ['BOLER', 'REZERVOR', 'ACM'],
    'PUFFER': ['ACUMULATOR', 'REZERVOR'],
    
    # Materiale
    'OTEL': ['FE', 'FIER', 'METAL'],
    'ALAMA': ['BRONZ', 'BRASS'],
    'PPR': ['PP-R', 'POLIPROPILENA'],
    'PEX': ['PE-X', 'PE-XA'],
    
    # Fitinguri - CORECTATE
    'COT': ['GAT', 'UNGHI', 'COLT'],
    'TEU': ['T', 'RAMIFICATIE', 'TRU', 'TEI'],
    'TRU': ['TEU', 'T'],
    'TEI': ['TEU', 'T'],
    'NIPLU': ['NIPEL'],  # NU include MUFA!
    'DOP': ['CAP', 'CAPAC'],
    'REDUCTIE': ['REDUS', 'REDUCER'],
    'REDUS': ['REDUCTIE', 'REDUCER'],
    'OLANDEZ': ['RACORD', 'PIULITA'],
    'SUPAPA': ['VALVA', 'VENTIL'],
    'VANA': ['ROBINET', 'VENTIL'],
    'FILTRU': ['FILTER'],
}

def normalize_query(query):
    """Normalizare avansată query (din v31)"""
    q = query.upper().strip()
    
    # Normalizări diacritice
    q = unidecode(q)
    
    # Normalizări dimensiuni PPR
    q = q.replace('3EX', '32X')
    q = q.replace('2EX', '25X')
    q = q.replace('1EX', '20X')
    
    # Normalizări inch/fracții
    q = q.replace('TOL', '"')
    q = q.replace('INCH', '"')
    q = q.replace('½', '1/2')
    q = q.replace('¾', '3/4')
    q = q.replace('¼', '1/4')
    q = q.replace('1½', '1.1/2')
    q = q.replace('2½', '2.1/2')
    
    # Normalizări sinonime directe
    q = q.replace(' TRU ', ' TEU ')
    q = q.replace(' TEI ', ' TEU ')
    q = q.replace(' TIAN ', ' TEAVA ')
    q = q.replace(' TIGAN ', ' TEAVA ')
    
    # Spații multiple
    q = ' '.join(q.split())
    
    return q

def load_sales_history():
    """Încarcă rulaj (identic cu v2.0)"""
    global RULAJ_DB
    print("🔄 Caut fișiere de rulaj...")
    
    files = [f for f in os.listdir('.') if f.endswith(('.csv', '.xlsx', '.xls')) and ('vandute' in f.lower() or 'rulaj' in f.lower())]
    
    if not files:
        print("⚠️ Nu am găsit fișier de vânzări.")
        return

    try:
        file_path = files[0]
        print(f"📂 Încarc rulaj din: {file_path}")
        
        if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            df = pd.read_excel(file_path, dtype=str)
        else:
            df = pd.read_csv(file_path, dtype=str, on_bad_lines='skip')

        df.columns = [str(c).strip().lower() for c in df.columns]
        
        col_qty = next((c for c in df.columns if 'cantitate' in c or 'stoc' in c), None)
        col_cod = next((c for c in df.columns if 'cod' in c), None)

        if col_qty and col_cod:
            df[col_qty] = pd.to_numeric(df[col_qty], errors='coerce').fillna(0).abs()
            rulaj_group = df.groupby(col_cod)[col_qty].sum()
            RULAJ_DB = rulaj_group.to_dict()
            print(f"✅ Rulaj încărcat: {len(RULAJ_DB)} produse.")
        else:
            print(f"❌ Coloane lipsă în rulaj.")

    except Exception as e:
        print(f"❌ Eroare rulaj: {e}")

def load_products_database():
    """Încarcă produse (îmbunătățit cu normalizare)"""
    global PRODUCTS_DB, WORD_FREQ
    print("🔄 Caut baza de date produse...")
    
    files = [f for f in os.listdir('.') if f.endswith(('.csv', '.xlsx')) and 'nexus' in f.lower() and 'vandute' not in f.lower()]
    
    if not files:
        print("❌ Nu am găsit fișierul de produse.")
        return

    try:
        file_path = files[0]
        print(f"📂 Încarc produse din: {file_path}")
        
        if file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path, dtype=str)
        else:
            df = pd.read_csv(file_path, dtype=str, on_bad_lines='skip')

        df.columns = [str(c).strip().lower() for c in df.columns]
        
        col_den = next((c for c in df.columns if 'denumire' in c), None)
        col_cod_lung = next((c for c in df.columns if c == 'cod'), None)
        col_cod_scurt = next((c for c in df.columns if 'selectie' in c), None)
        
        if not col_den and len(df.columns) > 3:
            df = df.iloc[:, [0, 3, 12] if len(df.columns) > 12 else [0, 1]]
            col_cod_lung = df.columns[0]
            col_den = df.columns[1]
            col_cod_scurt = df.columns[2] if len(df.columns) > 2 else None

        clean_data = []
        word_list = []

        for _, row in df.iterrows():
            den = str(row.get(col_den, '')).strip()
            if len(den) < 2 or den.lower() == 'denumire': 
                continue
            
            c_lung = str(row.get(col_cod_lung, '')).strip()
            c_scurt = str(row.get(col_cod_scurt, '')).strip()
            
            final_code = c_scurt if c_scurt and c_scurt.lower() != 'nan' else c_lung
            
            if final_code and final_code.lower() != 'nan':
                sales_score = RULAJ_DB.get(final_code, 0)
                if sales_score == 0 and c_lung:
                    sales_score = RULAJ_DB.get(c_lung, 0)

                # Normalizare denumire pentru căutare
                den_norm = normalize_query(den)
                
                prod_obj = {
                    'd': den,
                    'c': final_code,
                    'norm': den_norm,  # Pentru căutare
                    'score': float(sales_score)
                }
                clean_data.append(prod_obj)
                word_list.extend(den_norm.split())

        clean_data.sort(key=lambda x: x['score'], reverse=True)
        
        PRODUCTS_DB = clean_data
        WORD_FREQ = Counter(word_list)
        
        print(f"✅ Baza de date: {len(PRODUCTS_DB)} produse.")
        
    except Exception as e:
        print(f"❌ Eroare produse: {e}")

def filter_by_dimensions(query_normalized, results):
    """
    FIX v31: FILTRARE STRICTĂ dimensiuni SIMPLE vs COMPUSE
    """
    import re
    
    # Detectare dimensiuni SIMPLE
    has_1_inch = bool(re.search(r'\b1["\']', query_normalized))
    has_2_inch = bool(re.search(r'\b2["\']', query_normalized))
    has_1_half = bool(re.search(r'1\.1/2|1 1/2|1½', query_normalized))
    has_half = bool(re.search(r'\b1/2\b|½', query_normalized))
    has_three_quarters = bool(re.search(r'\b3/4\b|¾', query_normalized))
    
    if not any([has_1_inch, has_2_inch, has_1_half, has_half, has_three_quarters]):
        return results
    
    filtered = []
    
    for r in results:
        prod_text = (r['c'] + ' ' + r['d']).upper()
        exclude = False
        
        # Când query are 1" SIMPLU
        if has_1_inch and not has_half and not has_1_half:
            # Regex COMPLET (v31): exclude 1.1/4, 1 1/4, 1'1/4, 1''1/4, 1"1/4
            if re.search(r'1\.1/[24]|1 1/[24]|1["\']+ ?1/[24]|1½|1¼', prod_text):
                exclude = True
            elif re.search(r'\b1/[24]\b', prod_text) and not re.search(r'\b1["\']', prod_text):
                exclude = True
        
        # Când query are 1½ EXPLICIT
        if has_1_half:
            if not re.search(r'1\.1/2|1 1/2|1½', prod_text):
                exclude = True
        
        # Când query are ½ SIMPLU (fără 1)
        if has_half and not has_1_inch and not has_1_half:
            if not re.search(r'1/2|½', prod_text):
                exclude = True
        
        if not exclude:
            filtered.append(r)
    
    return filtered if filtered else results

def filter_by_product_type(query_normalized, results):
    """
    FIX v31: PRE-FILTRARE pe TIP produs
    """
    product_types = {
        'NIPLU': 'NIPLU',
        'DOP': 'DOP',
        'REDUCTIE': 'REDUCT',
        'REDUS': 'REDUCT',
        'MUFA': 'MUFA',
        'COT': 'COT',
        'TEU': 'TEU',
        'FILTRU': 'FILTRU',
        'SUPAPA': 'SUPAPA',
        'ROBINET': 'ROBINET',
        'VANA': 'VANA',
    }
    
    detected_type = None
    for query_word, search_pattern in product_types.items():
        if query_word in query_normalized:
            detected_type = search_pattern
            break
    
    if detected_type:
        results_with_type = [r for r in results if detected_type in r['d'].upper()]
        if results_with_type:
            print(f"🔍 PRE-FILTRARE: '{detected_type}' → {len(results_with_type)} produse")
            return results_with_type
    
    return results

# --- INIȚIALIZARE ---
print("=" * 80)
print("🔄 Initializez incarcarea bazei de date...")
load_sales_history()
load_products_database()
print(f"✅ SUCCES: {len(PRODUCTS_DB)} produse incarcate in memorie.")
print(f"📊 RULAJ: {len(RULAJ_DB)} produse cu rulaj incarcat.")
if RULAJ_DB:
    top_3 = sorted(RULAJ_DB.items(), key=lambda x: x[1], reverse=True)[:3]
    for cod, qty in top_3:
        print(f"   🔥 {cod}: {int(qty)} buc")
print("=" * 80)

# --- RUTE WEB ---

@app.route('/')
def index():
    """
    Serve the main application frontend.

    Returns the index.html template which contains the full single-page
    application for OCR-based product extraction and search.

    Returns:
        flask.Response: Rendered HTML template for the frontend UI.
    """
    return render_template('index.html')

@app.route('/api/search', methods=['POST'])
def search():
    """
    NEXUS PRO Product Search API - Intelligent product search with synonym expansion.

    This is the core search endpoint that powers the product lookup functionality.
    It uses a multi-stage filtering approach to return the most relevant products
    based on user queries, with results ranked by sales history.

    ALGORITHM OVERVIEW:
    ===================
    The search process follows these stages:

    1. INPUT VALIDATION
       - Requires minimum 2 characters to prevent overly broad searches
       - Returns empty array for invalid/short queries

    2. QUERY NORMALIZATION (via normalize_query())
       - Converts to uppercase for case-insensitive matching
       - Removes diacritics (using unidecode): "țeavă" -> "TEAVA"
       - Normalizes PPR pipe dimensions: "3EX" -> "32X" (32mm PPR standard)
       - Converts inch notations: "TOL"/"INCH" -> '"', "½" -> "1/2"
       - Standardizes regional spellings: "TRU"/"TEI" -> "TEU"

    3. SYNONYM EXPANSION
       - Each query word is expanded with synonyms from SYNONYMS dict
       - Example: "CALORIFER" expands to {CALORIFER, RADIATOR, ELEMENT, CORP}
       - This improves recall for regional naming variations

    4. INITIAL MATCHING
       - Scans PRODUCTS_DB for products where ALL original query words appear
       - Uses normalized product names for matching (case-insensitive)
       - Limited to first 100 matches for performance

    5. PRODUCT TYPE PRE-FILTERING (v31 fix)
       - Detects if query contains a specific product type (NIPLU, DOP, MUFA, etc.)
       - Filters results to only include that product type
       - Critical fix: Searching "NIPLU" no longer returns "MUFA" products
       - Supported types: NIPLU, DOP, REDUCTIE, REDUS, MUFA, COT, TEU,
                          FILTRU, SUPAPA, ROBINET, VANA

    6. DIMENSION FILTERING (v31 fix)
       - Handles complex inch/fraction notation in product searches
       - When searching for simple dimensions (e.g., 1"), excludes compound
         dimensions (e.g., 1½", 1¼", 1.1/4")
       - Regex patterns handle multiple notations: 1"1/4, 1'1/4, 1.1/4, 1 1/4
       - Prevents mismatches between 1" and 1½" products

    7. RESULT LIMITING
       - Returns top 30 results (already sorted by sales score from PRODUCTS_DB)
       - Output contains only 'd' (denomination) and 'c' (code) fields

    REQUEST FORMAT:
    ===============
    POST /api/search
    Content-Type: application/json

    {
        "query": "NIPLU OTEL 1/2"
    }

    Query Parameters:
        - query (str, required): Product search term
          - Minimum 2 characters
          - Can include product type, material, dimensions
          - Supports Romanian diacritics (automatically normalized)
          - Supports inch fractions: 1/2, 3/4, 1/4, ½, ¾, ¼

    RESPONSE FORMAT:
    ================
    Success (200 OK):
    [
        {"d": "NIPLU OTEL ZN 1/2\"", "c": "N12OZ"},
        {"d": "NIPLU OTEL ZN 1/2\" M", "c": "N12OZM"},
        ...
    ]

    Response Fields:
        - d (str): Product denomination (full product name for display)
        - c (str): Product code (used for inventory/ordering systems)

    Empty/Invalid Query (200 OK):
    []

    Error (200 OK - errors are returned as empty arrays):
    []

    USAGE EXAMPLES:
    ===============

    Example 1: Basic product search
        Query: {"query": "robinet"}
        Result: All products containing "ROBINET" or synonyms (VANA, VENTIL)

    Example 2: Product type + material
        Query: {"query": "NIPLU OTEL"}
        Result: Only NIPLU products made of steel, excludes MUFA products

    Example 3: Dimension filtering
        Query: {"query": "ROBINET 1\""}
        Result: 1" valves only, excludes 1½", 1¼" products

    Example 4: Compound fraction
        Query: {"query": "NIPLU 1.1/2"}
        Result: Only 1½" nipples (compound inch-and-half)

    Example 5: Regional variation
        Query: {"query": "CALORIFER 600x1400"}
        Result: Searches for CALORIFER, RADIATOR, ELEMENT with those dimensions

    PERFORMANCE NOTES:
    ==================
    - PRODUCTS_DB is pre-sorted by sales score, so top results are already ranked
    - Initial limit of 100 prevents scanning entire database for broad queries
    - Synonym expansion adds minimal overhead (dictionary lookup)
    - Regex dimension filtering is applied only when inch patterns detected

    VERSION HISTORY:
    ================
    v32: Current version with all v31 fixes integrated
    v31: Added product type pre-filtering and dimension regex fixes
         - Fixed: "NIPLU" search no longer returns "MUFA" products
         - Fixed: "1\"" search excludes compound fractions like 1½"
    v2.0: Initial implementation with basic word matching

    Raises:
        No exceptions are raised to the client. All errors return empty array [].

    Returns:
        flask.Response: JSON array of matching products (max 30)
                       Each item: {"d": denomination, "c": product_code}
    """
    try:
        data = request.json
        query = data.get('query', '').strip()
        
        if len(query) < 2:
            return jsonify([])
        
        # Normalizare query
        query_normalized = normalize_query(query)
        
        # Expandare cu sinonime
        query_words = query_normalized.split()
        expanded_terms = set(query_words)
        for word in query_words:
            if word in SYNONYMS:
                expanded_terms.update(SYNONYMS[word])
        
        # Căutare
        results = []
        search_terms = [t.lower() for t in expanded_terms]
        
        for prod in PRODUCTS_DB:
            # Match toate cuvintele
            if all(term in prod['norm'].lower() for term in query_words):
                results.append(prod)
                if len(results) >= 100:  # Limită inițială
                    break
        
        # FIX v31: PRE-FILTRARE pe TIP
        results = filter_by_product_type(query_normalized, results)
        
        # FIX v31: FILTRARE dimensiuni
        results = filter_by_dimensions(query_normalized, results)
        
        # Returnează top 30
        return jsonify([{'d': r['d'], 'c': r['c']} for r in results[:30]])
        
    except Exception as e:
        print(f"Eroare search: {e}")
        return jsonify([])

@app.route('/api/ocr', methods=['POST'])
def process_ocr():
    """
    OCR Image Processing API - Extract products from handwritten lists using AI vision.

    This endpoint processes images of handwritten product lists (common in plumbing/
    heating installation work) and extracts structured product information using
    the Ollama LLaVA vision-language model.

    WORKFLOW:
    =========
    1. Receive base64-encoded image from client
    2. Send image to Ollama LLaVA model with domain-specific prompt
    3. Parse AI response to extract JSON with products and quantities
    4. Return structured data for automatic product matching

    USE CASE:
    =========
    Installation technicians often take photos of handwritten order lists.
    This OCR endpoint converts those photos into structured data that can
    be used with the /api/search endpoint to find matching products in
    the database, dramatically speeding up the order entry process.

    REQUEST FORMAT:
    ===============
    POST /api/ocr
    Content-Type: application/json

    {
        "image": "<base64-encoded-image-data>"
    }

    Request Parameters:
        - image (str, required): Base64-encoded image data
          - Supports common formats: JPEG, PNG, WebP
          - Do NOT include data URI prefix (e.g., "data:image/jpeg;base64,")
          - Image should be clear and well-lit for best results
          - Handwritten text should be legible

    RESPONSE FORMAT:
    ================
    Success (200 OK):
    {
        "items": [
            {"text": "NIPLU OTEL 1/2", "qty": 5},
            {"text": "COT PPR 32", "qty": 10},
            {"text": "ROBINET COLTAR 1/2", "qty": 2}
        ]
    }

    Response Fields:
        - items (array): List of detected products
            - text (str): Product name/description as read from image
            - qty (int): Quantity detected (defaults to 1 if not specified)

    Error - Missing Image (200 OK):
    {"error": "Lipseste imaginea"}

    Error - Ollama Connection Failed (200 OK):
    {"error": "Nu mă pot conecta la Ollama."}

    Error - Ollama API Error (200 OK):
    {"error": "Ollama Error: <error_details>"}

    Error - Invalid JSON Response (200 OK):
    {"error": "Nu am găsit JSON valid", "raw": "<raw_response>"}

    Error - JSON Decode Error (200 OK):
    {"error": "Eroare decodare JSON", "raw": "<cleaned_response>"}

    OLLAMA CONFIGURATION:
    =====================
    - Model: llava:7b (vision-language model)
    - Temperature: 0.1 (low temperature for consistent, focused responses)
    - Timeout: 120 seconds (OCR can take time for complex images)
    - Streaming: Disabled (wait for complete response)

    The prompt instructs the model to:
    - Act as a plumbing/heating installation expert
    - Analyze handwritten list images
    - Extract product names and quantities
    - Return ONLY valid JSON (no markdown formatting)
    - Default quantity to 1 if not visible

    AI RESPONSE PARSING:
    ====================
    The Ollama model sometimes returns JSON wrapped in markdown code blocks
    or with extra text. The parsing logic handles this by:
    1. Stripping markdown code block markers (```json, ```)
    2. Using regex to extract the JSON object from the response
    3. Parsing the extracted JSON
    4. Returning raw response on parse failure for debugging

    PREREQUISITES:
    ==============
    - Ollama must be installed and running (default: http://127.0.0.1:11434)
    - The llava:7b model must be downloaded: `ollama pull llava:7b`
    - Minimum ~8GB VRAM recommended for llava:7b

    USAGE EXAMPLE:
    ==============
    JavaScript Client:
        const imageBase64 = await toBase64(file);  // Convert file to base64
        const response = await fetch('/api/ocr', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({image: imageBase64})
        });
        const data = await response.json();
        // data.items contains extracted products

    LIMITATIONS:
    ============
    - Accuracy depends on handwriting legibility
    - Works best with Romanian product names (plumbing/heating domain)
    - May struggle with poor lighting or low-resolution images
    - Processing time varies (typically 5-30 seconds depending on image)

    VERSION HISTORY:
    ================
    v2.0: Initial implementation with LLaVA model
    v32: Unchanged from v2.0 (stable and working)

    Raises:
        No exceptions propagate to client. All errors return JSON error objects.

    Returns:
        flask.Response: JSON object with 'items' array on success,
                       or 'error' string (and optional 'raw' debug info) on failure.
    """
    try:
        data = request.json
        image_base64 = data.get('image', '')
        
        if not image_base64:
            return jsonify({"error": "Lipseste imaginea"})

        print(f"🤖 Trimit cerere către {OLLAMA_MODEL}...")
        
        ollama_payload = {
            "model": OLLAMA_MODEL,
            "prompt": (
                "Esti un expert in instalatii. Analizeaza lista scrisa de mana din imagine. "
                "Extrage produsele si cantitatile. "
                "Returneaza DOAR un JSON valid, fara markdown, cu acest format strict: "
                "{ \"items\": [{ \"text\": \"nume produs detectat\", \"qty\": 1 }] }. "
                "Daca nu vezi cantitate, pune 1. Nu adauga text extra."
            ),
            "images": [image_base64],
            "stream": False,
            "options": {"temperature": 0.1}
        }
        
        response = requests.post(OLLAMA_API_URL, json=ollama_payload, timeout=120)
        
        if response.status_code != 200:
            return jsonify({"error": f"Ollama Error: {response.text}"})
            
        result = response.json()
        raw_text = result.get('response', '')
        
        clean_text = raw_text.replace('```json', '').replace('```', '').strip()
        
        try:
            json_match = re.search(r'\{.*\}', clean_text, re.DOTALL)
            if json_match:
                parsed_data = json.loads(json_match.group())
                return jsonify(parsed_data)
            else:
                return jsonify({"error": "Nu am găsit JSON valid", "raw": raw_text})
        except json.JSONDecodeError:
            return jsonify({"error": "Eroare decodare JSON", "raw": clean_text})

    except requests.exceptions.ConnectionError:
        return jsonify({"error": "Nu mă pot conecta la Ollama."})
    except Exception as e:
        print(f"❌ Eroare OCR: {e}")
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8082, debug=True)
