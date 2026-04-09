from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from typing import List, Dict, Any
import numpy as np

from federated import Client, Aggregator, CustomLogisticRegression

app = FastAPI(title="FMLaaS API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State
clients = []
aggregator = None
X_test_global, y_test_global = None, None
n_features_global = 10

class InitRequest(BaseModel):
    num_clients: int = 4
    num_samples: int = 1500

class PredictRequest(BaseModel):
    features: List[float]

@app.post("/api/initialize")
def initialize(req: InitRequest):
    global clients, aggregator, X_test_global, y_test_global, n_features_global
    
    # Generate balanced binary classification data
    X, y = make_classification(n_samples=req.num_samples, n_features=n_features_global, 
                               n_informative=8, n_redundant=1, n_classes=2, random_state=42)
    
    X_train, X_test_global, y_train, y_test_global = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Split data among clients to simulate decentralized data
    clients = []
    chunk_size = len(X_train) // req.num_clients
    for i in range(req.num_clients):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i < req.num_clients - 1 else len(X_train)
        client_X = X_train[start:end]
        client_y = y_train[start:end]
        clients.append(Client(client_id=f"Client-{i+1}", X=client_X, y=client_y))

    # Initialize Central Aggregator
    aggregator = Aggregator(n_features=n_features_global)
    
    # Evaluate initial (random weights) -> version 0
    initial_acc = aggregator.evaluate(X_test_global, y_test_global)
    
    return {
        "message": f"Initialized {req.num_clients} clients.",
        "test_samples": len(X_test_global),
        "initial_accuracy": initial_acc,
        "history": aggregator.history
    }

@app.post("/api/train_round")
def train_round():
    global clients, aggregator, X_test_global, y_test_global
    if not clients or aggregator is None:
        raise HTTPException(status_code=400, detail="System not initialized. Call /api/initialize first.")
    
    current_w = aggregator.global_weights
    current_b = aggregator.global_bias
    
    # 1. Distribute model & Train locally
    client_updates = []
    for client in clients:
        # clients train locally and return weights+bias with differential privacy noise
        w, b = client.train(current_w, current_b, noise_scale=0.02)
        client_updates.append((w, b))
        
    # 2. Server performs FedAvg
    aggregator.aggregate(client_updates)
    
    # 3. Evaluate new global model
    new_acc = aggregator.evaluate(X_test_global, y_test_global)
    
    return {
        "version": aggregator.version,
        "accuracy": new_acc,
        "history": aggregator.history
    }

@app.get("/api/status")
def get_status():
    global aggregator, clients
    if not aggregator:
        return {"status": "uninitialized"}
        
    return {
        "status": "ready",
        "num_clients": len(clients),
        "current_version": aggregator.version,
        "history": aggregator.history,
    }

@app.get("/api/sample")
def get_sample():
    global X_test_global, y_test_global
    if X_test_global is None:
        raise HTTPException(status_code=400, detail="Not initialized")
    
    # Pick a random sample from the test set for prediction testing
    idx = np.random.randint(0, len(X_test_global))
    return {"features": X_test_global[idx].tolist(), "true_label": int(y_test_global[idx])}

@app.post("/api/predict")
def predict(req: PredictRequest):
    global aggregator
    if not aggregator:
        raise HTTPException(status_code=400, detail="Not initialized")
        
    model = CustomLogisticRegression(n_features=n_features_global)
    model.set_params(aggregator.global_weights, aggregator.global_bias)
    
    x_input = np.array([req.features])
    prob = model.predict_proba(x_input)[0]
    pred = model.predict(x_input)[0]
    
    return {
        "prediction": int(pred),
        "probability": float(prob),
        "version_used": aggregator.version
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
