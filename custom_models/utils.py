
import cv2
import numpy as np
import cv2
import numpy as np
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tf_keras as keras
from tf_keras.models import model_from_json
import json
import tensorflow as tf

# Set channel first as per training scripts
tf.keras.backend.set_image_data_format('channels_first')

def read_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {path}")
    return img

def preprocess_image(img):
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # Binarize
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary

def load_model(json_path, weights_path):
    with open(json_path, 'r') as f:
        model_json = json.load(f)
        # Handle case where json is a string inside json (double encoded) or direct dict
        if isinstance(model_json, str):
            model_json = json.loads(model_json)
        
    model = model_from_json(json.dumps(model_json))
    model.load_weights(weights_path)
    return model

def split_lines(img):
    # Horizontal projection
    proj = np.sum(img, axis=1)
    
    lines = []
    start = -1
    
    # Simple threshold-based segmentation
    # Assuming white text on black background (from preprocess_image INV)
    threshold = 1 
    
    for i, val in enumerate(proj):
        if val > threshold and start == -1:
            start = i
        elif val <= threshold and start != -1:
            lines.append(img[start:i, :])
            start = -1
            
    if start != -1:
        lines.append(img[start:, :])
        
    return lines

def split_words(line_img):
    # Vertical projection
    proj = np.sum(line_img, axis=0)
    
    words = []
    start = -1
    threshold = 1
    
    # Heuristic for word gap vs char gap would be needed here
    # For now, simple split
    
    # To distinguish words, we usually look for larger gaps using a gap threshold
    gaps = []
    is_gap = True
    current_gap = 0
    
    # First pass to find gap sizes could be useful, but let's stick to simple segmentation
    # and assume the user wants simple blobs for now. 
    # Better approach: find all disconnected components (words) based on a spacing threshold.
    
    cols = line_img.shape[1]
    last_end = 0
    
    segments = []
    
    for i, val in enumerate(proj):
        if val > threshold and start == -1:
            # Word start
            if i - last_end > 10: # Arbitrary threshold for word gap
                 pass
            start = i
        elif val <= threshold and start != -1:
            segments.append((start, i))
            start = -1
            
    # Naive grouping into words (this is a simplification)
    # Ideally we use a threshold on (start - prev_end)
    
    if not segments:
        return []

    words = []
    current_word_segments = [segments[0]]
    
    for i in range(1, len(segments)):
        prev_end = current_word_segments[-1][1]
        curr_start = segments[i][0]
        
        if curr_start - prev_end > 15: # Pixel gap threshold for word
            # Flush current word
            w_start = current_word_segments[0][0]
            w_end = current_word_segments[-1][1]
            words.append(line_img[:, w_start:w_end])
            current_word_segments = [segments[i]]
        else:
            current_word_segments.append(segments[i])
            
    # Flush last word
    if current_word_segments:
        w_start = current_word_segments[0][0]
        w_end = current_word_segments[-1][1]
        words.append(line_img[:, w_start:w_end])
            
    return words

def split_chars(word_img):
    # Vertical projection
    proj = np.sum(word_img, axis=0)
    
    chars = []
    start = -1
    threshold = 1
    
    for i, val in enumerate(proj):
        if val > threshold and start == -1:
            start = i
        elif val <= threshold and start != -1:
            chars.append(word_img[:, start:i])
            start = -1
            
    if start != -1:
        chars.append(word_img[:, start:])
        
    return chars

def predict(img_chunk, char_model, vg_model):
    # Resize to 32x32
    # Maintain aspect ratio? Training script implies simple resize or patch extraction.
    # Given the simplicity, let's just resize.
    
    resized = cv2.resize(img_chunk, (32, 32))
    
    # Preprocess for model (0-1 float, channels first)
    # Shape: (1, 1, 32, 32)
    input_data = resized.astype('float32') / 255.0
    input_data = input_data.reshape(1, 1, 32, 32)
    
    c_prob = char_model.predict(input_data, verbose=0)
    v_prob = vg_model.predict(input_data, verbose=0)
    
    c = np.argmax(c_prob)
    v = np.argmax(v_prob)
    
    return c, v
