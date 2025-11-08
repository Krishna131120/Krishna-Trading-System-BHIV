# Krishna Trading System BHIV (Blackhole Infiverse)

## 🚀 AI-Powered Stock Prediction & Trading System

A comprehensive machine learning-based stock prediction system featuring advanced technical indicators, ensemble models, and real-time API integration.

## ✨ Features

- **90+ Technical Indicators**: Comprehensive feature engineering with momentum, volatility, trend, and volume indicators
- **Ensemble ML Models**: 
  - LightGBM baseline
  - XGBoost baseline
  - DQN (Deep Q-Network) reinforcement learning agent
- **Real-time API**: FastAPI-based REST API with JWT authentication
- **Multi-timeframe Analysis**: Support for multiple prediction horizons (1, 5, 15, 30 days)
- **Rate Limiting**: Built-in API rate limiting for production use
- **Caching System**: Efficient data and feature caching
- **MCP Integration**: Model Context Protocol adapter for seamless integration

## 📋 Requirements

See `requirements.txt` for full dependencies. Key packages include:
- FastAPI
- LightGBM
- XGBoost
- TensorFlow
- pandas
- yfinance
- scikit-learn

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/Krishna131120/Krishna-Trading-System-BHIV.git
cd Krishna-Trading-System-BHIV
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp config.env.template .env
# Edit .env with your configuration
```

4. Generate JWT secret:
```bash
python generate_jwt_secret.py
```

## 🚀 Usage

### Start the API Server
```bash
python api/server.py
```

### Interactive Mode
```bash
python run_interactive.py
```

### Test the API
```bash
python test_api.py
```

## 📊 API Endpoints

- `POST /auth/register` - Register new user
- `POST /auth/login` - Login and get JWT token
- `POST /predict` - Get stock predictions
- `POST /feedback` - Submit prediction feedback
- `GET /health` - Health check

See `POSTMAN_SETUP.txt` and the Postman collection for detailed API documentation.

## 📁 Project Structure

```
├── api/                    # API server and authentication
├── core/                   # Core prediction logic
│   ├── models/            # ML model implementations
│   ├── config.py          # Configuration management
│   ├── data_ingest.py     # Data fetching and preprocessing
│   ├── features.py        # Feature engineering
│   └── utils.py           # Utility functions
├── data/                  # Data storage (cached)
├── logs/                  # Application logs
├── models/                # Trained model storage
└── requirements.txt       # Python dependencies
```

## 🔐 Authentication

The API uses JWT (JSON Web Token) authentication. Register a user, login to get a token, and include it in subsequent requests:

```bash
Authorization: Bearer <your_token>
```

## 📈 Model Performance

The system uses an ensemble approach combining:
- Traditional ML (LightGBM, XGBoost) for baseline predictions
- Reinforcement Learning (DQN) for adaptive trading strategies
- Feature importance analysis for interpretability

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

**Krishna**
- GitHub: [@Krishna131120](https://github.com/Krishna131120)

## 📚 Documentation

- `COMPLETE_SYSTEM.txt` - Complete system documentation
- `MCP_INTEGRATION_REPORT.txt` - MCP integration details
- `FEEDBACK_SYSTEM_GUIDE.txt` - Feedback system guide
- `CURL_EXAMPLES.txt` - cURL command examples
- `POSTMAN_SETUP.txt` - Postman collection setup

## ⚠️ Disclaimer

This software is for educational and research purposes only. Always do your own research and consult with financial advisors before making investment decisions. Past performance does not guarantee future results.

---

**Built with ❤️ using Python, FastAPI, and Machine Learning**

