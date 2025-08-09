from flask import Flask, render_template, request, redirect, url_for
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import numpy as np
from ml_model import predict_page_faults, train_model

app = Flask(__name__)

# Train model at startup
model = train_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/simulate', methods=['POST'])
def simulate():
    # Get form data
    page_sequence = list(map(int, request.form['page_sequence'].split(',')))
    memory_size = int(request.form['memory_size'])
    algorithm = request.form['algorithm']
    
    # Run traditional algorithm
    trad_result = run_traditional_algorithm(page_sequence, memory_size, algorithm)
    
    # Run AI prediction
    ai_result = predict_page_faults(model, page_sequence, memory_size)
    
    # Generate comparison chart
    chart = generate_comparison_chart(trad_result, ai_result)
    
    return render_template('results.html',
                         trad_result=trad_result,
                         ai_result=ai_result,
                         comparison_chart=chart)

def run_traditional_algorithm(pages, frames, algorithm):
    memory = []
    page_faults = 0
    steps = []
    
    for i, page in enumerate(pages):
        fault = False
        
        if page not in memory:
            fault = True
            page_faults += 1
            
            if len(memory) >= frames:
                if algorithm == "FIFO":
                    memory.pop(0)
                elif algorithm == "LRU":
                    # Find least recently used
                    lru_page = min(memory, key=lambda p: pages[:i][::-1].index(p))
                    memory.remove(lru_page)
                elif algorithm == "OPT":
                    # Find page not used for longest time in future
                    furthest = -1
                    replace_page = None
                    for p in memory:
                        try:
                            next_use = pages[i+1:].index(p)
                        except ValueError:
                            next_use = float('inf')
                        if next_use > furthest:
                            furthest = next_use
                            replace_page = p
                    memory.remove(replace_page)
            
            memory.append(page)
        
        steps.append({
            'step': i + 1,
            'page': page,
            'memory_state': ', '.join(map(str, memory)) if memory else '-',
            'fault': fault
        })
    
    return {
        'algorithm': algorithm,
        'page_faults': page_faults,
        'fault_rate': (page_faults / len(pages)) * 100,
        'steps': steps
    }

def generate_comparison_chart(trad_result, ai_result):
    fig, ax = plt.subplots(figsize=(10, 5))
    
    labels = ['Traditional', 'AI Prediction']
    faults = [trad_result['page_faults'], ai_result['page_faults']]
    rates = [trad_result['fault_rate'], ai_result['fault_rate']]
    
    x = np.arange(len(labels))
    width = 0.35
    
    ax.bar(x - width/2, faults, width, label='Page Faults')
    ax.bar(x + width/2, rates, width, label='Fault Rate (%)')
    
    ax.set_ylabel('Count/Percentage')
    ax.set_title('Comparison: Traditional vs AI')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    
    # Save plot to bytes
    buf = BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()
    
    return base64.b64encode(buf.read()).decode('utf-8')

if __name__ == '__main__':
    app.run(debug=True)