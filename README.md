# OsteoScan AI — Final Project

An advanced AI-powered Osteoporosis Detection System that analyzes clinical patient data and DXA scan images.

## Features
- **Dual Classification**: Support for clinical numerical data (Random Forest) and Image Analysis (CNN/Heuristic).
- **Interactive Dashboard**: Real-time analytical graphs showing diagnosis distribution, age trends, and BMD metrics.
- **Lifestyle Recommendations**: Personalized diet, exercise, and safety advice based on diagnosis results.
- **Modern UI**: Dark-themed, responsive dashboard with intuitive navigation.

## Project Structure
- `flask_app/`: Core web application
  - `app.py`: Main Flask server and prediction logic.
  - `templates/`: HTML templates (Dashboard, Results, etc.)
  - `static/`: CSS, JS, and user-uploaded images.
- `dxa_images/`: Organized training dataset (sorted by class).
- `best_osteoporosis_model.pkl`: Trained numerical classifier.
- `scaler.pkl`: Feature normalization for numerical data.
- `train_cnn.py`: Script to train/update the deep learning model.

## Quick Start
1. Install dependencies:
   ```bash
   pip install flask joblib scikit-learn pillow tensorflow
   ```
2. Start the server:
   ```bash
   python app.py

   ```
3. Open http://127.0.0.1:5000 in your browser.

## Training the CNN (Optional)
If you wish to retrain the image classification model:
1. Ensure your images are in the `dxa_images/` directory.
2. Run `python train_cnn.py`.
3. The app will automatically detect and use the new `.h5` model file.
