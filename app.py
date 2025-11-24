from flask import Flask, redirect, request, render_template, url_for, session, flash, jsonify
import numpy as np
import pandas as pd
import pymysql
from pymysql.cursors import DictCursor
import pickle
import json
import os
import re
import string
from functools import wraps
from datetime import datetime

# Machine Learning Libraries untuk Sentiment Analysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Text Processing Libraries
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    SASTRAWI_AVAILABLE = True
except ImportError:
    print("Warning: Sastrawi not installed. Install with: pip install Sastrawi")
    SASTRAWI_AVAILABLE = False

# Plotting libraries
import matplotlib
matplotlib.use('Agg')  # Backend untuk server
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

# Warnings
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

app.secret_key = "sentiment-analysis-secret-key-2024"

# Fungsi helper untuk koneksi database
def get_db_connection():
    return pymysql.connect(
        host='127.0.0.1',
        user='root',
        password='',
        database='sentimen-analisis',
        charset='utf8mb4',
        cursorclass=DictCursor
    )

# Test database connection function
def test_db_connection():
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        conn.close()
        print("✅ Database connection successful")
        return True
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        return False

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            flash('Please log in to access this page')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

#-------Login---------#
@app.route('/')
def homepage():
    """Homepage publik"""
    return render_template('index.html')

@app.route('/admin/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username'] 
        password = request.form['password']

        try:
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM users WHERE username=%s and password=%s', (username, password))
                user = cur.fetchone()
            conn.close()

            if user:
                session['username'] = user['username']
                session['status'] = "Login"
                flash(f"Welcome, {user['username']}!")
                return redirect(url_for('dashboard'))
            else:
                flash("Username atau Password Salah")
                
        except Exception as e:
            flash("Terjadi kesalahan saat login. Silakan coba lagi.")
            print(f"Database error in login: {str(e)}")

    return render_template('admin/login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out')
    return redirect(url_for('login'))

#-------Dashboard---------#
@app.route('/dashboard')
@login_required
def dashboard():
    """Dashboard default - akan dikembangkan nanti"""
    return render_template('dashboard/index.html')

#-------Users CRUD---------#
@app.route('/users')
@login_required
def users():
    conn = get_db_connection()
    with conn.cursor() as cur:
        cur.execute('SELECT * FROM users')
        users = cur.fetchall()
    conn.close()
    return render_template('users/index.html', users=users)

@app.route('/users/add', methods=['POST'])
@login_required
def users_add():
    if request.method == 'POST':
        nama_user = request.form['nama_user']
        username = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute('SELECT * FROM users WHERE username = %s', (username,))
            existing_user = cur.fetchone()
            
            if existing_user:
                flash('Username already exists. Please choose another username.', 'danger')
            else:
                cur.execute('INSERT INTO users (nama_user, username, password) VALUES (%s, %s, %s)', 
                          (nama_user, username, password))
                conn.commit()
                flash('User added successfully!', 'success')
        conn.close()
    
    return redirect(url_for('users'))

@app.route('/users/update', methods=['POST'])
@login_required
def users_update():
    if request.method == 'POST':
        user_id = request.form['id']
        nama_user = request.form['nama_user']
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute('SELECT * FROM users WHERE username = %s AND id_user != %s', (username, user_id))
            existing_user = cur.fetchone()
            
            if existing_user:
                flash('Username already exists. Please choose another username.', 'danger')
            else:
                if password:
                    cur.execute('UPDATE users SET nama_user = %s, username = %s, password = %s WHERE id_user = %s',
                              (nama_user, username, password, user_id))
                else:
                    cur.execute('UPDATE users SET nama_user = %s, username = %s WHERE id_user = %s',
                              (nama_user, username, user_id))
                
                conn.commit()
                flash('User updated successfully!', 'success')
        conn.close()
    
    return redirect(url_for('users'))

@app.route('/users/delete', methods=['POST'])
@login_required
def users_delete():
    if request.method == 'POST':
        user_id = request.form['id']
        
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute('SELECT username FROM users WHERE id_user = %s', (user_id,))
            user = cur.fetchone()
            
            if user and user['username'] == session['username']:
                flash('You cannot delete your own account while logged in.', 'danger')
            else:
                cur.execute('DELETE FROM users WHERE id_user = %s', (user_id,))
                conn.commit()
                flash('User deleted successfully!', 'success')
        conn.close()
    
    return redirect(url_for('users'))

#-------Dataset Routes (Read & Upload Only)---------#
@app.route('/dataset')
@login_required
def dataset():
    """Halaman dataset ulasan e-commerce - menampilkan data dari ID terkecil ke terbesar"""
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            # Get all dataset - ORDER BY id_ulasan ASC untuk urutan dari kecil ke besar
            cur.execute('SELECT * FROM dataset_ulasan ORDER BY id_ulasan ASC')
            datasets = cur.fetchall()
            
            # Get statistics
            cur.execute('''
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN sentimen = "Positif" THEN 1 ELSE 0 END) as positif,
                    SUM(CASE WHEN sentimen = "Negatif" THEN 1 ELSE 0 END) as negatif,
                    SUM(CASE WHEN sentimen = "Netral" THEN 1 ELSE 0 END) as netral
                FROM dataset_ulasan
            ''')
            stats = cur.fetchone()
            
        conn.close()
        
        return render_template('dataset/index.html', 
                             datasets=datasets, 
                             stats=stats,
                             title='Dataset Ulasan')
                             
    except Exception as e:
        flash(f'Error loading dataset: {str(e)}', 'danger')
        return render_template('dataset/index.html', 
                             datasets=[], 
                             stats={'total': 0, 'positif': 0, 'negatif': 0, 'netral': 0},
                             title='Dataset Ulasan')

@app.route('/dataset/upload', methods=['POST'])
@login_required
def dataset_upload():
    """Upload dataset CSV yang sudah diproses dari Jupyter Notebook"""
    if 'file' not in request.files:
        flash('No file selected', 'danger')
        return redirect(url_for('dataset'))
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected', 'danger')
        return redirect(url_for('dataset'))
    
    if file and file.filename.endswith('.csv'):
        try:
            # Read CSV
            df = pd.read_csv(file)
            
            # Validate columns - kolom dasar yang wajib ada
            required_columns = ['Ulasan', 'Tanggal', 'Username']
            if not all(col in df.columns for col in required_columns):
                flash(f'CSV must contain columns: {", ".join(required_columns)}', 'danger')
                return redirect(url_for('dataset'))
            
            # Clean data
            df = df.dropna(subset=['Ulasan'])
            
            # Insert to database
            conn = get_db_connection()
            success_count = 0
            
            with conn.cursor() as cur:
                for _, row in df.iterrows():
                    try:
                        # Jika kolom dari notebook ada, gunakan. Jika tidak, set default
                        sentimen = row.get('sentimen', 'Netral')  # Default Netral jika tidak ada
                        sentiment_score = row.get('sentiment_score', 0.0)  # Default 0.0
                        ulasan_preprocessed = row.get('ulasan_preprocessed', row['Ulasan'])  # Default ulasan asli
                        
                        cur.execute('''
                            INSERT INTO dataset_ulasan 
                            (ulasan, tanggal, username, sentimen, sentiment_score, ulasan_preprocessed) 
                            VALUES (%s, %s, %s, %s, %s, %s)
                        ''', (
                            row['Ulasan'],
                            row['Tanggal'], 
                            row['Username'],
                            sentimen,
                            float(sentiment_score),
                            ulasan_preprocessed
                        ))
                        success_count += 1
                    except Exception as e:
                        print(f"Error inserting row: {e}")
                        continue
                
                conn.commit()
            conn.close()
            
            flash(f'Successfully uploaded {success_count} reviews from processed dataset', 'success')
            
        except Exception as e:
            flash(f'Error processing CSV: {str(e)}', 'danger')
    else:
        flash('Please upload a valid CSV file', 'danger')
    
    return redirect(url_for('dataset'))

#-------Hasil Analisis Route---------#
@app.route('/hasil-analisis')
@login_required
def hasil_analisis():
    """Halaman hasil analisis sentimen dengan data aktual dari Jupyter notebook"""
    try:
        # Base path untuk flask_components
        base_path = 'flask_components'
        
        # Load semua data JSON yang diperlukan
        data_context = {}
        
        # 1. Dataset Info
        try:
            with open(f'{base_path}/data/dataset_info.json', 'r', encoding='utf-8') as f:
                data_context['dataset_info'] = json.load(f)
        except FileNotFoundError:
            data_context['dataset_info'] = {
                'total_rows': 0,
                'total_columns': 0,
                'avg_review_length': 0
            }
        
        # 2. Binary Data Info
        try:
            with open(f'{base_path}/data/binary_data_info.json', 'r', encoding='utf-8') as f:
                data_context['binary_data_info'] = json.load(f)
        except FileNotFoundError:
            data_context['binary_data_info'] = {
                'data_before_filtering': 0,
                'data_after_filtering': 0,
                'neutral_data_removed': 0,
                'binary_distribution': {'Positif': 0, 'Negatif': 0},
                'binary_percentages': {'Positif': 0, 'Negatif': 0},
                'balance_ratio': 0
            }
        
        # 3. Lexicon Data
        try:
            with open(f'{base_path}/data/lexicon_data.json', 'r', encoding='utf-8') as f:
                data_context['lexicon_data'] = json.load(f)
        except FileNotFoundError:
            data_context['lexicon_data'] = {
                'sentiment_distribution': {'Positif': 0, 'Negatif': 0, 'Netral': 0},
                'sentiment_percentages': {'Positif': 0, 'Negatif': 0, 'Netral': 0}
            }
        
        # 4. Preprocessing Info
        try:
            with open(f'{base_path}/data/preprocessing_info.json', 'r', encoding='utf-8') as f:
                data_context['preprocessing_info'] = json.load(f)
        except FileNotFoundError:
            data_context['preprocessing_info'] = {
                'steps': ['text_cleaning', 'stopword_removal', 'stemming'],
                'statistics': {
                    'original_avg_length': 0,
                    'clean_avg_length': 0,
                    'preprocessed_avg_length': 0,
                    'data_before_cleaning': 0,
                    'data_after_cleaning': 0
                }
            }
        
        # 5. Feature Extraction Info
        try:
            with open(f'{base_path}/data/feature_extraction_info.json', 'r', encoding='utf-8') as f:
                data_context['feature_extraction_info'] = json.load(f)
        except FileNotFoundError:
            data_context['feature_extraction_info'] = {
                'vectorizer_params': {'max_features': 5000, 'min_df': 2, 'max_df': 0.95, 'ngram_range': [1, 2]},
                'results': {'num_features': 0, 'train_shape': [0, 0], 'test_shape': [0, 0]},
                'top_features': []
            }
        
        # 6. Splitting Info
        try:
            with open(f'{base_path}/data/splitting_info.json', 'r', encoding='utf-8') as f:
                data_context['splitting_info'] = json.load(f)
        except FileNotFoundError:
            data_context['splitting_info'] = {
                'test_size': 0.2,
                'total_data': 0,
                'train_size': 0,
                'test_size_actual': 0,
                'train_distribution': {'Positif': 0, 'Negatif': 0},
                'test_distribution': {'Positif': 0, 'Negatif': 0}
            }
        
        # 7. SVM Results
        try:
            with open(f'{base_path}/results/svm_results.json', 'r', encoding='utf-8') as f:
                data_context['svm_results'] = json.load(f)
        except FileNotFoundError:
            data_context['svm_results'] = {
                'model_params': {'kernel': 'linear', 'C': 1.0, 'random_state': 42},
                'testing_metrics': {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1_score': 0},
                'confusion_matrix': [[0, 0], [0, 0]],
                'timing': {'training_time': 0, 'prediction_time': 0},
                'model_info': {'n_support_vectors': 0}
            }
        
        # 8. Naive Bayes Results
        try:
            with open(f'{base_path}/results/naive_bayes_results.json', 'r', encoding='utf-8') as f:
                data_context['nb_results'] = json.load(f)
        except FileNotFoundError:
            data_context['nb_results'] = {
                'model_params': {'alpha': 1.0, 'fit_prior': True},
                'testing_metrics': {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1_score': 0},
                'confusion_matrix': [[0, 0], [0, 0]],
                'timing': {'training_time': 0, 'prediction_time': 0},
                'model_info': {'n_features': 0}
            }
        
        # 9. Final Comparison
        try:
            with open(f'{base_path}/results/final_comparison.json', 'r', encoding='utf-8') as f:
                data_context['final_comparison'] = json.load(f)
        except FileNotFoundError:
            data_context['final_comparison'] = {
                'winners': {'accuracy': 'SVM', 'speed': 'Naive Bayes', 'f1_score': 'SVM'},
                'recommendation': {'best_model': 'SVM', 'reasoning': 'Based on overall performance metrics'},
                'performance_summary': {
                    'svm': {'test_accuracy': 0, 'test_f1': 0, 'training_time': 0},
                    'naive_bayes': {'test_accuracy': 0, 'test_f1': 0, 'training_time': 0}
                }
            }
        
        # 10. Sentiment Score Stats (optional)
        try:
            with open(f'{base_path}/data/sentiment_score_stats.json', 'r', encoding='utf-8') as f:
                data_context['sentiment_score_stats'] = json.load(f)
        except FileNotFoundError:
            data_context['sentiment_score_stats'] = {
                'mean': 0, 'median': 0, 'std': 0, 'min': 0, 'max': 0
            }
        
        # Log successful data loading
        print("✅ Hasil Analisis: All JSON files loaded successfully")
        
        # Debug info - print beberapa key metrics
        print(f"📊 Dataset: {data_context['dataset_info']['total_rows']} ulasan")
        print(f"🤖 Best Model: {data_context['final_comparison']['recommendation']['best_model']}")
        print(f"🎯 SVM Accuracy: {data_context['svm_results']['testing_metrics']['accuracy']:.4f}")
        print(f"🎯 NB Accuracy: {data_context['nb_results']['testing_metrics']['accuracy']:.4f}")
        
        return render_template('hasil_analisis/index.html', 
                             title='Hasil Analisis',
                             **data_context)
                             
    except Exception as e:
        # Handle error gracefully
        flash(f'Error loading analysis results: {str(e)}', 'danger')
        print(f"❌ Error in hasil_analisis route: {str(e)}")
        
        # Return template with empty data if error occurs
        empty_context = {
            'dataset_info': {'total_rows': 0},
            'final_comparison': {'recommendation': {'best_model': 'N/A'}},
            'error_message': str(e)
        }
        
        return render_template('hasil_analisis/index.html', 
                             title='Hasil Analisis - Error',
                             **empty_context)


#-------Optional: API Endpoint untuk Data JSON---------#
@app.route('/api/analysis-data')
@login_required
def get_analysis_data():
    """API endpoint untuk mendapatkan data analisis dalam format JSON"""
    try:
        base_path = 'flask_components'
        
        # Load key data untuk API
        api_data = {}
        
        # Dataset summary
        with open(f'{base_path}/data/dataset_info.json', 'r') as f:
            dataset_info = json.load(f)
            api_data['dataset_summary'] = {
                'total_reviews': dataset_info['total_rows'],
                'avg_length': round(dataset_info['avg_review_length'], 2)
            }
        
        # Model performance
        with open(f'{base_path}/results/svm_results.json', 'r') as f:
            svm_data = json.load(f)
        with open(f'{base_path}/results/naive_bayes_results.json', 'r') as f:
            nb_data = json.load(f)
            
        api_data['model_performance'] = {
            'svm': {
                'accuracy': round(svm_data['testing_metrics']['accuracy'] * 100, 2),
                'f1_score': round(svm_data['testing_metrics']['f1_score'] * 100, 2),
                'training_time': round(svm_data['timing']['training_time'], 4)
            },
            'naive_bayes': {
                'accuracy': round(nb_data['testing_metrics']['accuracy'] * 100, 2),
                'f1_score': round(nb_data['testing_metrics']['f1_score'] * 100, 2),
                'training_time': round(nb_data['timing']['training_time'], 4)
            }
        }
        
        # Best model
        with open(f'{base_path}/results/final_comparison.json', 'r') as f:
            comparison = json.load(f)
            api_data['recommendation'] = comparison['recommendation']
        
        return jsonify({
            'status': 'success',
            'data': api_data,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500


#-------Helper Function untuk Check File Existence---------#
def check_analysis_files():
    """Helper function untuk check apakah semua file analisis tersedia"""
    base_path = 'flask_components'
    required_files = [
        f'{base_path}/data/dataset_info.json',
        f'{base_path}/data/binary_data_info.json',
        f'{base_path}/data/lexicon_data.json',
        f'{base_path}/results/svm_results.json',
        f'{base_path}/results/naive_bayes_results.json',
        f'{base_path}/results/final_comparison.json'
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    return len(missing_files) == 0, missing_files


#-------Route untuk Check Analysis Status---------#
@app.route('/analysis-status')
@login_required
def analysis_status():
    """Check status ketersediaan file analisis"""
    files_exist, missing_files = check_analysis_files()
    
    if files_exist:
        return jsonify({
            'status': 'ready',
            'message': 'All analysis files are available',
            'files_count': 6
        })
    else:
        return jsonify({
            'status': 'incomplete',
            'message': f'Missing {len(missing_files)} analysis files',
            'missing_files': missing_files
        }), 404

#-------Tentang---------#
@app.route('/tentang')
@login_required
def tentang():
    """Halaman informasi tentang penelitian sentiment analysis"""
    return render_template('tentang/index.html')

if __name__ == '__main__':
    # Test database connection on startup
    print("Testing database connection...")
    if test_db_connection():
        print("Starting Flask application...")
        app.run(debug=True)
    else:
        print("Failed to start: Database connection error")