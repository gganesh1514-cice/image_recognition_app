from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import sqlite3
import os
import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['DATABASE'] = 'database.db'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Initialize database
def init_db():
    with sqlite3.connect(app.config['DATABASE']) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        ''')
        # Add default user if not exists
        cursor.execute("SELECT * FROM users WHERE username = 'ganesh'")
        if not cursor.fetchone():
            hashed_pw = generate_password_hash('cice')
            cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", ('ganesh', hashed_pw))
        conn.commit()

# Image Matcher Class (same as before with minor adjustments)
class ImageMatcher:
    def __init__(self):
        self.detector = cv2.ORB_create(nfeatures=1000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
    def extract_features(self, image_path):
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        keypoints, descriptors = self.detector.detectAndCompute(img, None)
        return keypoints, descriptors
    
    def compare_images(self, img1_path, img2_path):
        try:
            kp1, des1 = self.extract_features(img1_path)
            kp2, des2 = self.extract_features(img2_path)
            
            if des1 is None or des2 is None:
                return 0.0
                
            matches = self.bf.match(des1, des2)
            
            if len(matches) > 0:
                similarity = len(matches) / ((len(kp1) + len(kp2)) / 2)
                return similarity
            return 0.0
        except Exception as e:
            print(f"Error comparing images: {e}")
            return 0.0
    
    def is_image_in_set(self, query_image_path, reference_image_paths, similarity_threshold=0.5):
        highest_similarity = 0.0
        best_match = None
        
        for ref_path in reference_image_paths:
            similarity = self.compare_images(query_image_path, ref_path)
            if similarity > highest_similarity:
                highest_similarity = similarity
                best_match = ref_path
                
            if highest_similarity >= 0.9:
                break
                
        is_present = highest_similarity >= similarity_threshold
        return is_present, best_match, highest_similarity

# Helper function to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Routes
@app.route('/')
def home():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        with sqlite3.connect(app.config['DATABASE']) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
            user = cursor.fetchone()
            
            if user and check_password_hash(user[2], password):
                session['username'] = username
                flash('Login successful!', 'success')
                return redirect(url_for('dashboard'))
            else:
                flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        # Check if files were uploaded
        if 'query_image' not in request.files or 'reference_images' not in request.files:
            flash('No files uploaded', 'danger')
            return redirect(request.url)
        
        query_file = request.files['query_image']
        reference_files = request.files.getlist('reference_images')
        
        # Validate query image
        if query_file.filename == '':
            flash('No query image selected', 'danger')
            return redirect(request.url)
        
        if not allowed_file(query_file.filename):
            flash('Invalid file type for query image', 'danger')
            return redirect(request.url)
        
        # Validate reference images
        if len(reference_files) < 1 or reference_files[0].filename == '':
            flash('No reference images selected', 'danger')
            return redirect(request.url)
        
        # Save query image
        query_filename = secure_filename(query_file.filename)
        query_path = os.path.join(app.config['UPLOAD_FOLDER'], query_filename)
        query_file.save(query_path)
        
        # Save reference images
        reference_paths = []
        for file in reference_files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                reference_paths.append(filepath)
        
        # Process images
        matcher = ImageMatcher()
        is_present, best_match, similarity = matcher.is_image_in_set(query_path, reference_paths)
        
        return render_template('results.html', 
                             query_image=query_path,
                             is_present=is_present,
                             best_match=best_match,
                             similarity=similarity)
    
    return render_template('dashboard.html')

if __name__ == '__main__':
    init_db()
    # Create uploads directory if it doesn't exist
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    app.run(debug=True)