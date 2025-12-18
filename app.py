from flask import Flask, render_template, send_from_directory, jsonify, request, redirect, url_for
import os
import csv
import pandas as pd

app = Flask(__name__)

# Paths
IMAGES_DIR = "/scratch90/russ/app4steve/misclassed_volumes"
LABELS_FILE = "/scratch90/mcnamast/projects/AMD_classifier/src/outputs/scenario_2/predictions.csv"
OUTPUT_FILE = "/scratch90/russ/AMDClassifier_review_app/output/NJ_annotations.csv"

# Disease options (added Unsure/NA option)
DISEASE_OPTIONS = {
    0: "No Apparent Aging Changes",
    1: "Early AMD",
    2: "Intermediate AMD",
    3: "Late AMD - NV Only",
    4: "Late AMD - GA Only",
    5: "Late AMD - GA+NV",
    99: "Unsure / NA"
}

def load_predictions_data():
    """Load the full predictions dataframe"""
    if os.path.exists(LABELS_FILE):
        try:
            df = pd.read_csv(LABELS_FILE)
            # Ensure id column exists
            if 'id' not in df.columns:
                df['id'] = df['ptid'].astype(str) + '_' + df['filenote'].astype(str)
            return df
        except Exception as e:
            print(f"Error loading predictions: {e}")
            return pd.DataFrame()
    return pd.DataFrame()

def load_user_predictions():
    if os.path.exists(OUTPUT_FILE):
        try:
            df = pd.read_csv(OUTPUT_FILE)
            # Ensure id column exists
            if 'id' not in df.columns:
                df['id'] = df['ptid'].astype(str) + '_' + df['filenote'].astype(str)
            return df
        except Exception as e:
            print(f"Error loading predictions: {e}")
            return pd.DataFrame()
    return pd.DataFrame()

def save_user_labels(labels_dict):
    """Save user labels to CSV, preserving original columns"""
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    df = load_predictions_data()
    
    if df.empty:
        print("Warning: No existing data to update")
        return
    
    # Filter to only misclassified volumes
    df = df[df['true_label'] != df['predicted_label']].copy()
    
    # Add user_disease_list column if it doesn't exist
    if 'user_disease_list' not in df.columns:
        df['user_disease_list'] = None
    
    # Update user_disease_list for volumes that were labeled
    for volume_id, disease_list in labels_dict.items():
        mask = df['id'] == volume_id
        df.loc[mask, 'user_disease_list'] = str(disease_list)
    
    # Save back to CSV
    df.to_csv(OUTPUT_FILE, index=False)

def load_user_labels():
    """Load user-provided disease labels from CSV"""
    labels_dict = {}
    df = load_user_predictions()
    
    if not df.empty and 'user_disease_list' in df.columns:
        for _, row in df.iterrows():
            volume_id = row['id']
            try:
                disease_list = eval(row['user_disease_list']) if pd.notna(row['user_disease_list']) else []
            except:
                disease_list = []
            labels_dict[volume_id] = disease_list
    
    return labels_dict

def get_all_volumes():
    """Get all misclassified volumes from images directory"""
    volumes = []
    
    if not os.path.exists(IMAGES_DIR):
        return volumes
    
    volume_names = [name for name in os.listdir(IMAGES_DIR) 
                   if os.path.isdir(os.path.join(IMAGES_DIR, name))]
    volume_names.sort()
    
    # Load predictions data
    df = load_predictions_data()
    user_labels_dict = load_user_labels()
    
    for volume_name in volume_names:
        # Find matching row in dataframe
        volume_data = df[df['id'] == volume_name]
        
        if not volume_data.empty:
            row = volume_data.iloc[0]
            true_label = int(row['true_label'])
            predicted_label = int(row['predicted_label'])
            is_correct = (true_label == predicted_label)
            
            # Only include misclassified volumes
            if is_correct:
                continue
            
            user_diseases = user_labels_dict.get(volume_name, [])
            is_annotated = len(user_diseases) > 0
            
            volumes.append({
                'name': volume_name,
                'is_annotated': is_annotated,
                'user_diseases': user_diseases,
                'ptid': row['ptid'],
                'filenote': row['filenote']
            })
    
    return volumes

@app.route('/')
def root():
    return redirect(url_for('list_volumes'))

@app.route('/volumes')
def list_volumes():
    volumes = get_all_volumes()
    
    # Calculate statistics
    total = len(volumes)
    annotated = len([v for v in volumes if v['is_annotated']])
    not_annotated = total - annotated
    
    return render_template('volumes.html', 
                         volumes=volumes, 
                         total=total,
                         annotated=annotated,
                         not_annotated=not_annotated,
                         disease_options=DISEASE_OPTIONS)

@app.route('/index')
def index():
    volume = request.args.get('volume')
    if not volume:
        return 'Missing volume parameter', 400
    
    # Load volume data (but we won't display labels to the clinician)
    df = load_predictions_data()
    volume_data = df[df['id'] == volume]
    
    volume_info = {}
    if not volume_data.empty:
        row = volume_data.iloc[0]
        volume_info = {
            'ptid': row['ptid'],
            'filenote': row['filenote']
        }
    
    # Load user labels for this volume
    user_labels_dict = load_user_labels()
    current_labels = user_labels_dict.get(volume, [])
    
    return render_template('index.html', 
                         volume=volume,
                         volume_info=volume_info,
                         disease_options=DISEASE_OPTIONS,
                         current_labels=current_labels)

@app.route('/image')
def serve_image():
    volume = request.args.get('volume')
    filename = request.args.get('filename')
    if not volume or not filename:
        return 'Missing volume or filename', 400
    image_folder = os.path.join(IMAGES_DIR, volume)
    return send_from_directory(image_folder, filename)

@app.route('/images_in_volume')
def images_in_volume():
    volume = request.args.get('volume')
    if not volume:
        return jsonify([])
    
    images_folder = os.path.join(IMAGES_DIR, volume)
    if not os.path.isdir(images_folder):
        return jsonify([])
    
    image_files = [f for f in os.listdir(images_folder) if f.lower().endswith('.png')]
    image_files.sort()
    return jsonify(image_files)

@app.route('/save_labels', methods=['POST'])
def save_labels_route():
    data = request.get_json()
    if not data or 'volume' not in data or 'diseases' not in data:
        return jsonify({'status': 'error', 'message': 'Invalid data'}), 400
    
    volume = data['volume']
    diseases = data['diseases']
    
    # Load existing labels
    labels_dict = load_user_labels()
    
    # Update or add this volume's labels
    labels_dict[volume] = diseases
    
    # Save back to CSV
    save_user_labels(labels_dict)
    
    return jsonify({'status': 'success', 'message': 'Labels saved'})

@app.route('/next_volume')
def get_next_volume():
    current_volume = request.args.get('volume')
    
    if not current_volume:
        return jsonify({'status': 'error', 'message': 'No current volume provided'}), 400
    
    volumes = get_all_volumes()
    volume_names = [v['name'] for v in volumes]
    
    try:
        current_index = volume_names.index(current_volume)
        if current_index < len(volume_names) - 1:
            next_volume = volume_names[current_index + 1]
            return jsonify({
                'status': 'success', 
                'next_volume': next_volume
            })
        else:
            return jsonify({'status': 'error', 'message': 'No more volumes available'})
    except ValueError:
        return jsonify({'status': 'error', 'message': 'Current volume not found'}), 400

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5001, debug=True)