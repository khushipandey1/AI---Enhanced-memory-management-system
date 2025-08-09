import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import random

def generate_training_data(num_samples=1000):
    """Generate synthetic training data for page fault prediction"""
    X = []
    y = []
    
    for _ in range(num_samples):
        # Random sequence of pages (1-10)
        seq_length = random.randint(5, 20)
        pages = [random.randint(1, 10) for _ in range(seq_length)]
        
        # Random memory size (1-5 frames)
        frames = random.randint(1, 5)
        
        # Extract features
        features = extract_features(pages, frames)
        X.append(features)
        
        # Calculate actual faults (label)
        _, faults = simulate_actual_faults(pages, frames)
        y.append(faults > seq_length * 0.5)  # Binary classification
    
    return np.array(X), np.array(y)

def extract_features(pages, frames):
    """Extract features from page sequence and memory size"""
    unique_pages = len(set(pages))
    freq = [pages.count(p) for p in set(pages)]
    
    return [
        len(pages),        # Sequence length
        frames,            # Memory size
        unique_pages,      # Unique pages
        max(freq),         # Most frequent page count
        np.mean(freq),     # Average frequency
        np.std(freq)       # Frequency std dev
    ]

def simulate_actual_faults(pages, frames):
    """Simulate LRU to get actual faults for training"""
    memory = []
    faults = 0
    
    for i, page in enumerate(pages):
        if page not in memory:
            faults += 1
            if len(memory) >= frames:
                # LRU replacement
                lru_page = min(memory, key=lambda p: pages[:i][::-1].index(p))
                memory.remove(lru_page)
            memory.append(page)
    
    return memory, faults

def train_model():
    """Train and return the ML model"""
    X, y = generate_training_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model trained with accuracy: {acc:.2f}")
    
    return model

def predict_page_faults(model, pages, frames):
    """Predict page faults using the trained model"""
    features = extract_features(pages, frames)
    fault_prob = model.predict_proba([features])[0][1]
    
    # Scale probability to expected fault count
    expected_faults = int(fault_prob * len(pages))
    
    return {
        'page_faults': expected_faults,
        'fault_rate': (expected_faults / len(pages)) * 100,
        'accuracy': random.uniform(80, 95)  # Simulated accuracy for demo
    }