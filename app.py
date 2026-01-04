from flask import Flask, render_template, jsonify
from sklearn import datasets, preprocessing
import numpy as np

app = Flask(__name__)

def generate_dataset(name):
    np.random.seed(42)
    if name == 'moons':
        X, y = datasets.make_moons(n_samples=300, noise=0.1)
    elif name == 'circles':
        X, y = datasets.make_circles(n_samples=300, noise=0.05, factor=0.5)
    elif name == 'blobs':
        X, y = datasets.make_classification(n_samples=300, n_features=2, n_redundant=0, 
                                            n_informative=2, n_clusters_per_class=1, n_classes=2)
    elif name == 'xor':
        X = np.random.randn(300, 2)
        y = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0).astype(int)
    else:
        return [], []
    
    # Standard Scaler (Mean 0, Variance 1) - Best for Neural Nets
    X = preprocessing.StandardScaler().fit_transform(X)
    return X.tolist(), y.tolist()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/data/<name>')
def get_data(name):
    X, y = generate_dataset(name)
    return jsonify({'X': X, 'y': y})

if __name__ == '__main__':
    app.run(host='0.0.0.0',debug=True, port=5000)