# This script calculates coside distance among words in the stimulai used for the AUDIT experiment with Clara Soberats (winter 2025)
# Generated with Gemini 2.5 and modified.
import pandas as pd
from gensim.models import KeyedVectors
import numpy as np
# from scipy.spatial.distance import cosine # Gensim's similarity method is usually sufficient

# --- Configuration ---
# Update these paths as per your file locations
INPUT_CSV_PATH = '/home/roberto/GDrive/TXT/Linguistics/Neurolinguistics/REPLAI_2022/Data/stim2.csv'  # Path to your input CSV file
OUTPUT_CSV_PATH = '/home/roberto/GDrive/TXT/Linguistics/Neurolinguistics/REPLAI_2022/Data/stim2-with-multidist.csv' # Path for the output CSV file

# IMPORTANT: Path to the pre-trained Italian Word2Vec model (.bin file)
# Example: 'model.bin' or 'wiki_it_CONTEXT_WORD2VEC_SKIPGRAM_HS_NLPL.bin'
# Please download model 40 from http://vectors.nlpl.eu/repository/ (see instructions above)
# and place the .bin file in your project directory or provide the full path.
MODEL_PATH = '/home/roberto/Corpora/model.bin' # <-- REPLACE WITH YOUR ACTUAL MODEL FILE PATH

# --- Load Word2Vec Model ---
# This can take some time and memory depending on the model's size.
try:
    print(f"Loading Word2Vec model from {MODEL_PATH}...")
    # If your model is in text format (.vec or .txt), set binary=False
    word_vectors = KeyedVectors.load_word2vec_format(MODEL_PATH, binary=True)
    print("Word2Vec model loaded successfully.")
except FileNotFoundError:
    print(f"ERROR: Word2Vec model file not found at '{MODEL_PATH}'.")
    print("Please download the model (e.g., model 40 from http://vectors.nlpl.eu/repository/),")
    print("extract the .bin file, and update the MODEL_PATH variable in the script.")
    exit()
except Exception as e:
    print(f"Error loading Word2Vec model: {e}")
    print("Please ensure the MODEL_PATH is correct and the file is a valid Word2Vec format.")
    exit()

# --- Load CSV Data ---
# Sample input data:
# D,Condition,Det1,N1,V,Det2,STIM,Mod,N,DP extended?
# 0,regular,il,cuoco,dispone,delle,quaglie,sul,astrofisica,
# 0,regular,un,uomo,allaccia,la,cintura,di,cirillico,Y
# 0,regular,un,uomo,allaccia,la,chiodi,di,ortensia,Y
# 1,regular,il,cuoco,dispone,delle,polli,sul,galline,

try:
    print(f"Loading CSV data from {INPUT_CSV_PATH}...")
    # Assuming no header row in the CSV, so pandas will assign numerical column names (0, 1, 2, ...)
    # The 'python' engine can be more robust for files with inconsistencies like trailing commas.
    # `quoting=3` (csv.QUOTE_NONE) assumes words themselves don't contain quotes that need special handling.
    df = pd.read_csv(INPUT_CSV_PATH, header=0, engine='python', quoting=3)
    print(f"CSV loaded. Shape: {df.shape}")

    # We need at least 9 columns for 7th (index 6) and 9th (index 8) words.
    # Your example data like "...,piatto," has 10 columns (0-9), where the last one is empty.
    if df.shape[1] < 9:
        print(f"Error: CSV file has fewer than 9 columns (found {df.shape[1]}).")
        print("The script expects words in the 7th (column index 6) and 9th (column index 8) positions.")
        exit()
except FileNotFoundError:
    print(f"Error: Input CSV file not found at {INPUT_CSV_PATH}")
    exit()
except Exception as e:
    print(f"Error loading CSV: {e}")
    exit()

# --- Function to Calculate Cosine Distance ---
def calculate_semantic_distance(word1_input, word2_input, model):
    """
    Calculates the cosine distance between two words using a Word2Vec model.
    Distance = 1 - Cosine Similarity.
    Returns np.nan if words are invalid, empty, or not in model vocabulary.
    """
    # Convert inputs to string to handle potential numeric types from CSV read, then normalize
    word1 = str(word1_input).strip().lower()
    word2 = str(word2_input).strip().lower()

    # Handle cases where words become empty strings after stripping (e.g. from empty cells)
    # or if they were originally "nan" from pd.NaN conversion.
    if not word1 or not word2 or word1 == "nan" or word2 == "nan":
        return np.nan

    if word1 in model and word2 in model:
        try:
            similarity = model.similarity(word1, word2)
            return 1 - similarity
        except Exception as e:
            # print(f"Could not calculate similarity for '{word1}' and '{word2}': {e}") # Optional logging
            return np.nan
    else:
        # For debugging:
        # missing = []
        # if word1 not in model: missing.append(word1)
        # if word2 not in model: missing.append(word2)
        # print(f"Warning: Word(s) not in model vocabulary: {', '.join(missing)}")
        return np.nan

# --- Calculate Distances and Add to DataFrame ---
print("Calculating semantic distances for words in column 7 (index 6) and column 9 (index 8)...")
distances_V_Obj = []
distances_Obj_Mod = []
distances_Subj_Obj = []

# Column indices for the words (0-based)
# "7th column counting from 1" is index 6
# "9th column counting from 1" is index 8
COL_WORD2 = 3
COL_WORD3 = 4
COL_WORD7 = 6
COL_WORD8 = 8

for index, row in df.iterrows():
    try:
        subj = row[COL_WORD2]
        verb = row[COL_WORD3]
        obj =  row[COL_WORD7]
        nmod = row[COL_WORD8]
        #print(f"word 1 is {word_a} and word 2 is {word_b}")
        distance_V_Obj = calculate_semantic_distance(verb, obj, word_vectors)
        distance_Obj_Mod = calculate_semantic_distance(obj, nmod, word_vectors)
        distance_Subj_Obj = calculate_semantic_distance(subj, obj, word_vectors)
        distances_V_Obj.append(distance_V_Obj)
        distances_Obj_Mod.append(distance_Obj_Mod)
        distances_Subj_Obj.append(distance_Subj_Obj)
    except KeyError:
        # This might happen if a row unexpectedly has fewer columns than COL_WORD1 or COL_WORD2
        print(f"Warning: Missing column {COL_WORD1} or {COL_WORD2} in row {index}. Appending NaN.")
        distances_V_Obj.append(np.nan)
    except Exception as e:
        print(f"Error processing row {index}: {e}. Appending NaN.")
        distances_V_Obj.append(np.nan)                        

# Add the new column for distances.
# If the original CSV has N columns (e.g., 10 columns, indexed 0 to 9),
# df.shape[1] will be 10. The new column will be df[10], making it the 11th column.
df[10] = distances_V_Obj
df[11] = distances_Obj_Mod
df[12] = distances_Subj_Obj

print("Semantic distances calculated and added as new columns.")

# --- Save the Updated DataFrame to a New CSV ---
try:
    print(f"Saving updated data to {OUTPUT_CSV_PATH}...")
    # Save without pandas index and without header to match the input style.
    # na_rep='' ensures NaN values are written as empty fields.
    # quoting=3 (csv.QUOTE_NONE) means fields will not be quoted.
    df.to_csv(OUTPUT_CSV_PATH, header=0, index=False, na_rep='', quoting=3)
    print(f"Successfully saved to {OUTPUT_CSV_PATH}")
except Exception as e:
    print(f"Error saving CSV: {e}")

print("Processing complete.")
