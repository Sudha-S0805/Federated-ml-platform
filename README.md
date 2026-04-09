# Federated Machine Learning as a Service (FMLaaS) Simulator

A decentralized, privacy-preserving AI training simulator with a complete full-stack demonstration.

## Structure
- `/backend`: A FastAPI-based REST API containing the FedAvg aggregation simulation and local dummy training logic (`scikit-learn` & `numpy`).
- `/frontend`: A sleek HTML/CSS/JS dashboard for initializing the client ecosystem, tracking global accuracy across Federated Communication rounds, and testing API deployment endpoints.

## Setup

### Backend
1. Navigate to the backend directory:
    ```bash
    cd backend
    ```
2. Install dependencies (we recommend using a virtual environment):
    ```bash
    pip install -r requirements.txt
    ```
3. Run the server:
    ```bash
    python main.py
    ```
    *(Alternatively: `uvicorn main:app --reload`)*
4. The server will host the FMLaaS logic at `http://localhost:8000`.

### Frontend
1. The frontend uses purely static files. No frameworks required!
2. You can open `frontend/index.html` directly in your browser.
    *Note: Keep the backend running to enable API calls from the User Interface!*

## Features Demo
- **Differential Privacy**: In `backend/federated.py`, Laplace noise is automatically injected locally onto the models before transacting to the central aggregator.
- **Federated Averaging**: Observe the model starting with weak initial weights, and via recursive distributed FedAvg aggregation, observe it converging to high validation accuracy without ever transferring raw simulated datasets.
- **RESTful Deployment**: Test the latest aggregated weights instantly using the UI's Inference testing component.
