from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os
import uuid
from PIL import Image

# Initialize Flask with paths to the flask_app subdirectory
app = Flask(__name__, 
            template_folder='flask_app/templates', 
            static_folder='flask_app/static')

# ── Paths ───────────────────────────────────────────────────────────────────
# Since app.py is now in the root, BASE_DIR is the root.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH   = os.path.join(BASE_DIR, 'best_osteoporosis_model.pkl')
SCALER_PATH  = os.path.join(BASE_DIR, 'scaler.pkl')
CNN_PATH     = os.path.join(BASE_DIR, 'cnn_osteoporosis_model.h5')
DATASET_PATH = os.path.join(BASE_DIR, 'dataset.csv')

# Uploads should still go into the static folder
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'flask_app', 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'}

# Load models
model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Try loading Keras CNN (optional)
cnn_model = None
try:
    from tensorflow.keras.models import load_model
    if os.path.exists(CNN_PATH):
        cnn_model = load_model(CNN_PATH)
        print("[INFO] CNN model loaded successfully.")
    else:
        print("[INFO] No CNN model file found – using heuristic image analysis.")
except Exception as e:
    print(f"[INFO] TensorFlow not available or model load failed: {e}")
    print("[INFO] Falling back to heuristic image analysis.")

# ── Constants ────────────────────────────────────────────────────────────────
FEATURES = [
    'SPINE_BMD', 'SPINE_TSCORE',
    'HIP_BMD',   'HIP_TSCORE',
    'HIPNECK_BMD','HIPNECK_TSCORE',
    'HEIGHT'
]

RESULT_INFO = {
    'Normal': {
        'color': '#22c55e', 'icon': '✅',
        'description': 'Your bone density is within the normal range (T-score ≥ -1.0). Keep maintaining a healthy lifestyle with calcium-rich diet and regular exercise.',
        'risk': 'Low', 'bg': '#f0fdf4'
    },
    'Osteopenia': {
        'color': '#f59e0b', 'icon': '⚠️',
        'description': 'Your bone density is slightly below normal (T-score between -1.0 and -2.5). This is a warning phase. Consult your doctor for lifestyle modifications and possible treatment.',
        'risk': 'Moderate', 'bg': '#fffbeb'
    },
    'Osteoporosis': {
        'color': '#ef4444', 'icon': '🔴',
        'description': 'Your bone density is significantly below normal (T-score ≤ -2.5). Osteoporosis indicates high fracture risk. Please consult a specialist immediately for treatment.',
        'risk': 'High', 'bg': '#fef2f2'
    }
}

RECOMMENDATIONS = {
    'Normal': {
        'diet': [
            'Maintain calcium intake (1000–1200 mg/day) via dairy, leafy greens, and fortified foods.',
            'Ensure adequate Vitamin D (600–800 IU/day) through sunlight and fatty fish.',
            'Include protein-rich foods to support bone matrix.',
            'Limit excess caffeine, alcohol, and high-sodium foods.'
        ],
        'exercise': [
            'Continue weight-bearing exercises 3–5 times per week (walking, jogging, dancing).',
            'Add resistance/strength training twice a week.',
            'Include balance and flexibility exercises (yoga, Tai Chi).',
            'Stay active throughout the day — avoid prolonged sitting.'
        ],
        'safety': [
            'Schedule bone density check every 2 years after age 50.',
            'Avoid smoking to maintain bone health.',
            'Wear supportive footwear to prevent falls.',
            'Maintain a healthy body weight.'
        ]
    },
    'Osteopenia': {
        'diet': [
            'Increase calcium intake to 1200 mg/day through supplements if needed.',
            'Take Vitamin D3 (1000–2000 IU/day) — discuss with your doctor.',
            'Add foods rich in magnesium and zinc (nuts, seeds, whole grains).',
            'Reduce alcohol, soda, and processed foods that leach calcium.',
            'Consider collagen peptide supplementation.'
        ],
        'exercise': [
            'Focus on weight-bearing and resistance training 4–5 days/week.',
            'Add high-impact activities like jumping or stair climbing (if safe).',
            'Work with a physiotherapist for bone-strengthening exercises.',
            'Include core strengthening to improve posture and reduce fracture risk.'
        ],
        'safety': [
            'Speak with your doctor about bisphosphonate therapy or HRT.',
            'Get a DEXA scan every 1–2 years to monitor progression.',
            'Remove home fall hazards (rugs, low lighting, cluttered floors).',
            'Wear hip protectors if at fall risk.',
            'Avoid heavy lifting without proper form.'
        ]
    },
    'Osteoporosis': {
        'diet': [
            'Supplement with Calcium (1200–1500 mg/day) in split doses for absorption.',
            'Take high-dose Vitamin D3 (2000–4000 IU/day) under medical supervision.',
            'Follow an anti-inflammatory diet rich in fruits and vegetables.',
            'Minimise alcohol (< 1 unit/day) and completely quit smoking.',
            'Increase protein intake to maintain bone mineral matrix.'
        ],
        'exercise': [
            'Gentle weight-bearing exercises under physiotherapy supervision.',
            'Avoid high-impact activities and heavy axial loading.',
            'Focus on balance training to prevent falls (standing on one leg, Tai Chi).',
            'Pool/water-based exercises for low joint stress.',
            'Perform daily low-impact walking (20–30 min).'
        ],
        'safety': [
            'Consult an endocrinologist or rheumatologist for medication (bisphosphonates, denosumab, teriparatide).',
            'Annual DEXA scan to monitor bone density changes.',
            'Fall-proof your home: grab bars, non-slip mats, night lights.',
            'Wear a medical alert bracelet and carry emergency contacts.',
            'Never skip prescribed medications, and review annually.',
            'Avoid spine flexion exercises (sit-ups, toe touches).'
        ]
    }
}

# ── Dashboard Logic ──────────────────────────────────────────────────────────
def get_dashboard_stats():
    """Reads dataset.csv and returns statistics for dashboard visualization."""
    stats = {
        'total_patients': 0,
        'diagnosis_dist': {'Normal': 0, 'Osteopenia': 0, 'Osteoporosis': 0},
        'age_groups': {},
        'bmd_trends': {'labels': [], 'spine': [], 'hip': []},
        'avg_tscore': 0,
        'tscore_dist': {'labels': [], 'counts': []},
        'model_accuracies': {
            'labels': ['Logistic Regression', 'Random Forest', 'SVM', 'Decision Tree', 'KNN', 'Gradient Boosting'],
            'accuracy_scores': [99.1, 100.0, 98.8, 100.0, 94.8, 100.0]
        }
    }
    
    if not os.path.exists(DATASET_PATH):
        return stats

    try:
        import csv
        with open(DATASET_PATH, encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            age_data = {} 
            total_t_score = 0
            t_count = 0
            tscores_list = []
            
            for row in reader:
                stats['total_patients'] += 1
                
                # 1. Diagnosis
                try:
                    t_spine = float(row.get('SPINE_TSCORE', 0))
                    t_hip = float(row.get('HIP_TSCORE', 0))
                    total_t_score += (t_spine + t_hip) / 2
                    t_count += 1
                    t_min = min(t_spine, t_hip)
                    
                    if t_min >= -1.0: diag = 'Normal'
                    elif t_min >= -2.5: diag = 'Osteopenia'
                    else: diag = 'Osteoporosis'
                    stats['diagnosis_dist'][diag] += 1

                    tscores_list.append(t_min)
                except: pass

                # 2. Age Distribution
                age_cat = row.get('AGE_CATEGORY', 'Unknown')
                stats['age_groups'][age_cat] = stats['age_groups'].get(age_cat, 0) + 1
                
                # 3. BMD Trends (for average BMD per age group)
                if age_cat not in age_data:
                    age_data[age_cat] = {'spine': [], 'hip': []}
                try:
                    age_data[age_cat]['spine'].append(float(row.get('SPINE_BMD', 0)))
                    age_data[age_cat]['hip'].append(float(row.get('HIP_BMD', 0)))
                except: pass

            # Sort age groups and calc averages
            sorted_ages = sorted(age_data.keys())
            stats['bmd_trends']['labels'] = sorted_ages
            for age in sorted_ages:
                avg_spine = sum(age_data[age]['spine']) / len(age_data[age]['spine']) if age_data[age]['spine'] else 0
                avg_hip = sum(age_data[age]['hip']) / len(age_data[age]['hip']) if age_data[age]['hip'] else 0
                stats['bmd_trends']['spine'].append(round(float(avg_spine), 3))
                stats['bmd_trends']['hip'].append(round(float(avg_hip), 3))
            
            if t_count > 0:
                stats['avg_tscore'] = round(float(total_t_score / t_count), 1)

            # 4. T-Score Distribution (for Histogram)
            if tscores_list:
                bins = np.arange(-4, 2.5, 0.5)
                counts, _ = np.histogram(tscores_list, bins=bins)
                stats['tscore_dist'] = {
                    'labels': [f"{round(float(bins[i]), 1)}" for i in range(len(bins)-1)],
                    'counts': [int(c) for c in counts]
                }
                
    except Exception as e:
        print(f"Error reading dataset: {e}")

    return stats

@app.route('/dashboard')
def dashboard():
    stats = get_dashboard_stats()
    return render_template('dashboard.html', stats=stats)

# ── Helpers ──────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_from_image_heuristic(filepath):
    """Heuristic bone density estimation from image pixel statistics."""
    with Image.open(filepath).convert('L') as img:
        img_resized = img.resize((256, 256))
        arr = np.array(img_resized, dtype=np.float32)

    mean_brightness = arr.mean()
    std_brightness  = arr.std()

    score = (mean_brightness / 255.0) - 0.3 * (std_brightness / 128.0)

    if score >= 0.55:
        label = 'Normal'
        confidence = round(min(0.55 + (score - 0.55) * 1.5, 0.97) * 100, 1)
    elif score >= 0.38:
        label = 'Osteopenia'
        confidence = round((0.5 + abs(score - 0.465) * 2) * 100, 1)
        confidence = min(confidence, 89.0)
    else:
        label = 'Osteoporosis'
        confidence = round(min(0.55 + (0.38 - score) * 1.8, 0.95) * 100, 1)

    image_features = {
        'Mean Brightness': f'{mean_brightness:.1f}',
        'Brightness Std':  f'{std_brightness:.1f}',
        'Density Score':   f'{score:.3f}'
    }
    return label, confidence, image_features


def predict_from_image_cnn(filepath):
    """Run inference using the loaded Keras CNN model."""
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    img = load_img(filepath, target_size=(224, 224))
    arr = img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    probs = cnn_model.predict(arr)[0]
    classes = ['Normal', 'Osteopenia', 'Osteoporosis']
    idx   = int(np.argmax(probs))
    label = classes[idx]
    confidence = round(float(probs[idx]) * 100, 1)
    image_features = {
        'Normal Prob':      f'{probs[0]*100:.1f}%',
        'Osteopenia Prob':  f'{probs[1]*100:.1f}%',
        'Osteoporosis Prob':f'{probs[2]*100:.1f}%'
    }
    return label, confidence, image_features


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_values = []
        for feature in FEATURES:
            val = request.form.get(feature)
            if val is None or val.strip() == '':
                return jsonify({'error': f'Missing value for {feature}'}), 400
            input_values.append(float(val))

        input_array  = np.array(input_values).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        prediction   = model.predict(input_scaled)[0]

        result = RESULT_INFO.get(prediction, {
            'color': '#6b7280', 'icon': '❓',
            'description': 'Unknown result.',
            'risk': 'Unknown', 'bg': '#f9fafb'
        })

        return render_template(
            'result.html',
            prediction=prediction,
            result=result,
            features=dict(zip(FEATURES, input_values)),
            recommendations=RECOMMENDATIONS.get(prediction, {})
        )

    except ValueError as e:
        return render_template('index.html', error=f'Invalid input: {str(e)}', active_tab='measurements')
    except Exception as e:
        return render_template('index.html', error=f'Prediction error: {str(e)}', active_tab='measurements')


@app.route('/predict_image', methods=['POST'])
def predict_image():
    try:
        if 'image' not in request.files:
            return render_template('index.html', error='No image file uploaded.', active_tab='image')

        file = request.files['image']
        if file.filename == '':
            return render_template('index.html', error='No file selected.', active_tab='image')

        if not allowed_file(file.filename):
            return render_template('index.html',
                                   error='Invalid file type. Please upload PNG, JPG, JPEG, BMP, TIFF, or WebP.',
                                   active_tab='image')

        ext       = file.filename.rsplit('.', 1)[1].lower()
        unique_fn = f"{uuid.uuid4().hex}.{ext}"
        filepath  = os.path.join(app.config['UPLOAD_FOLDER'], unique_fn)
        file.save(filepath)

        if cnn_model is not None:
            prediction, confidence, image_features = predict_from_image_cnn(filepath)
            method = 'CNN (Deep Learning)'
        else:
            prediction, confidence, image_features = predict_from_image_heuristic(filepath)
            method = 'Heuristic Image Analysis'

        result = RESULT_INFO.get(prediction, {
            'color': '#6b7280', 'icon': '❓',
            'description': 'Unknown result.',
            'risk': 'Unknown', 'bg': '#f9fafb'
        })

        # Static URL for the uploaded image
        image_url = f'/static/uploads/{unique_fn}'

        return render_template('image_result.html',
                               prediction=prediction,
                               result=result,
                               confidence=confidence,
                               image_url=image_url,
                               image_features=image_features,
                               method=method,
                               recommendations=RECOMMENDATIONS.get(prediction, {}))

    except Exception as e:
        return render_template('index.html', error=f'Image processing error: {str(e)}', active_tab='image')


@app.route('/predict_api', methods=['POST'])
def predict_api():
    try:
        data = request.get_json()
        input_values = [float(data[f]) for f in FEATURES]
        input_array  = np.array(input_values).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        prediction   = model.predict(input_scaled)[0]
        return jsonify({'prediction': prediction, 'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'error'}), 400


if __name__ == '__main__':
    app.run(debug=True)
