from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
import ta
from typing import List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="AI Stock Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class StockRequest(BaseModel):
    symbol: str
    period: str = "1y"

class PredictionResponse(BaseModel):
    symbol: str
    current_price: float
    predicted_price: float
    prediction_change_percent: float
    recommendation: str
    confidence_score: float
    technical_indicators: Dict
    risk_level: str
    analysis: str

class StockAnalyzer:
    def __init__(self):
        self.scaler = MinMaxScaler()
    
    def fetch_stock_data(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        """Fetch historical stock data"""
        try:
            stock = yf.Ticker(symbol)
            df = stock.history(period=period)
            if df.empty:
                raise ValueError(f"No data found for symbol {symbol}")
            return df
        except Exception as e:
            raise HTTPException(status_code=404, detail=f"Error fetching data: {str(e)}")
    
    def calculate_technical_indicators(self, df: pd.DataFrame) -> Dict:
        """Calculate various technical indicators"""
        try:
            # RSI (Relative Strength Index)
            df['RSI'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
            
            # MACD
            macd = ta.trend.MACD(df['Close'])
            df['MACD'] = macd.macd()
            df['MACD_Signal'] = macd.macd_signal()
            
            # Bollinger Bands
            bollinger = ta.volatility.BollingerBands(df['Close'])
            df['BB_High'] = bollinger.bollinger_hband()
            df['BB_Low'] = bollinger.bollinger_lband()
            df['BB_Mid'] = bollinger.bollinger_mavg()
            
            # Moving Averages
            df['SMA_20'] = ta.trend.SMAIndicator(df['Close'], window=20).sma_indicator()
            df['SMA_50'] = ta.trend.SMAIndicator(df['Close'], window=50).sma_indicator()
            df['EMA_12'] = ta.trend.EMAIndicator(df['Close'], window=12).ema_indicator()
            
            # Volume indicators
            df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
            
            # Average True Range (Volatility)
            df['ATR'] = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close']).average_true_range()
            
            return df
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error calculating indicators: {str(e)}")
    
    def prepare_features(self, df: pd.DataFrame) -> tuple:
        """Prepare features for ML model"""
        df = df.dropna()
        
        # Create lag features
        for i in range(1, 6):
            df[f'Close_Lag_{i}'] = df['Close'].shift(i)
            df[f'Volume_Lag_{i}'] = df['Volume'].shift(i)
        
        # Price momentum features
        df['Price_Change'] = df['Close'].pct_change()
        df['Price_Change_5d'] = df['Close'].pct_change(periods=5)
        df['Price_Change_10d'] = df['Close'].pct_change(periods=10)
        
        # Volatility features
        df['Volatility'] = df['Close'].rolling(window=10).std()
        
        df = df.dropna()
        
        feature_columns = [
            'RSI', 'MACD', 'MACD_Signal', 'SMA_20', 'SMA_50', 'EMA_12',
            'Volume_SMA', 'ATR', 'Close_Lag_1', 'Close_Lag_2', 'Close_Lag_3',
            'Close_Lag_4', 'Close_Lag_5', 'Volume_Lag_1', 'Volume_Lag_2',
            'Price_Change', 'Price_Change_5d', 'Price_Change_10d', 'Volatility'
        ]
        
        X = df[feature_columns].values
        y = df['Close'].values
        
        return X, y, df
    
    def train_and_predict(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """Train Random Forest model and make prediction"""
        # Use last 80% for training, predict next value
        split_idx = int(len(X) * 0.8)
        X_train, y_train = X[:split_idx], y[:split_idx]
        
        # Train model
        model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
        model.fit(X_train, y_train)
        
        # Predict next price
        last_features = X[-1].reshape(1, -1)
        predicted_price = model.predict(last_features)[0]
        
        # Calculate confidence based on recent prediction accuracy
        if len(X) > split_idx:
            X_test, y_test = X[split_idx:], y[split_idx:]
            predictions = model.predict(X_test)
            mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
            confidence = max(0, min(100, 100 - mape))
        else:
            confidence = 70.0
        
        return predicted_price, confidence
    
    def generate_recommendation(self, current_price: float, predicted_price: float, 
                               indicators: Dict, confidence: float) -> tuple:
        """Generate investment recommendation based on multiple factors"""
        change_percent = ((predicted_price - current_price) / current_price) * 100
        
        # Scoring system
        score = 0
        reasons = []
        
        # Price prediction score
        if change_percent > 5:
            score += 3
            reasons.append(f"Strong upward price prediction (+{change_percent:.1f}%)")
        elif change_percent > 2:
            score += 2
            reasons.append(f"Moderate upward price prediction (+{change_percent:.1f}%)")
        elif change_percent < -5:
            score -= 3
            reasons.append(f"Strong downward price prediction ({change_percent:.1f}%)")
        elif change_percent < -2:
            score -= 2
            reasons.append(f"Moderate downward price prediction ({change_percent:.1f}%)")
        
        # RSI analysis
        rsi = indicators.get('RSI', 50)
        if rsi < 30:
            score += 2
            reasons.append(f"RSI indicates oversold condition ({rsi:.1f})")
        elif rsi > 70:
            score -= 2
            reasons.append(f"RSI indicates overbought condition ({rsi:.1f})")
        
        # MACD analysis
        macd = indicators.get('MACD', 0)
        macd_signal = indicators.get('MACD_Signal', 0)
        if macd > macd_signal:
            score += 1
            reasons.append("MACD shows bullish signal")
        else:
            score -= 1
            reasons.append("MACD shows bearish signal")
        
        # Moving average analysis
        current = current_price
        sma_20 = indicators.get('SMA_20', current)
        sma_50 = indicators.get('SMA_50', current)
        
        if current > sma_20 > sma_50:
            score += 2
            reasons.append("Price above both moving averages (bullish)")
        elif current < sma_20 < sma_50:
            score -= 2
            reasons.append("Price below both moving averages (bearish)")
        
        # Confidence adjustment
        if confidence < 60:
            score = score * 0.7
            reasons.append(f"Lower confidence in prediction ({confidence:.1f}%)")
        
        # Generate recommendation
        if score >= 4:
            recommendation = "STRONG BUY"
            risk = "Medium"
        elif score >= 2:
            recommendation = "BUY"
            risk = "Medium"
        elif score >= -1:
            recommendation = "HOLD"
            risk = "Low"
        elif score >= -3:
            recommendation = "SELL"
            risk = "Medium"
        else:
            recommendation = "STRONG SELL"
            risk = "High"
        
        analysis = " | ".join(reasons[:3])
        
        return recommendation, risk, analysis
    
    def analyze_stock(self, symbol: str, period: str = "1y") -> PredictionResponse:
        """Complete stock analysis pipeline"""
        # Fetch data
        df = self.fetch_stock_data(symbol, period)
        
        # Calculate indicators
        df = self.calculate_technical_indicators(df)
        
        # Prepare features and train model
        X, y, df_processed = self.prepare_features(df)
        
        # Make prediction
        predicted_price, confidence = self.train_and_predict(X, y)
        
        # Get current price and indicators
        current_price = df['Close'].iloc[-1]
        
        indicators = {
            'RSI': float(df['RSI'].iloc[-1]),
            'MACD': float(df['MACD'].iloc[-1]),
            'MACD_Signal': float(df['MACD_Signal'].iloc[-1]),
            'SMA_20': float(df['SMA_20'].iloc[-1]),
            'SMA_50': float(df['SMA_50'].iloc[-1]),
            'EMA_12': float(df['EMA_12'].iloc[-1]),
            'BB_High': float(df['BB_High'].iloc[-1]),
            'BB_Low': float(df['BB_Low'].iloc[-1]),
            'ATR': float(df['ATR'].iloc[-1]),
            'Volume': float(df['Volume'].iloc[-1]),
            'Volume_SMA': float(df['Volume_SMA'].iloc[-1])
        }
        
        # Generate recommendation
        change_percent = ((predicted_price - current_price) / current_price) * 100
        recommendation, risk, analysis = self.generate_recommendation(
            current_price, predicted_price, indicators, confidence
        )
        
        return PredictionResponse(
            symbol=symbol.upper(),
            current_price=float(current_price),
            predicted_price=float(predicted_price),
            prediction_change_percent=float(change_percent),
            recommendation=recommendation,
            confidence_score=float(confidence),
            technical_indicators=indicators,
            risk_level=risk,
            analysis=analysis
        )

# Initialize analyzer
analyzer = StockAnalyzer()

@app.get("/")
async def root():
    return {
        "message": "AI Stock Predictor API",
        "version": "1.0",
        "endpoints": {
            "/predict": "POST - Get stock prediction and recommendation",
            "/stock/{symbol}": "GET - Get current stock data",
            "/health": "GET - Health check"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.post("/predict", response_model=PredictionResponse)
async def predict_stock(request: StockRequest):
    """
    Predict stock price and provide investment recommendation
    """
    try:
        result = analyzer.analyze_stock(request.symbol, request.period)
        return result
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/stock/{symbol}")
async def get_stock_info(symbol: str):
    """
    Get current stock information
    """
    try:
        stock = yf.Ticker(symbol)
        info = stock.info
        hist = stock.history(period="5d")
        
        return {
            "symbol": symbol.upper(),
            "name": info.get("longName", symbol),
            "current_price": hist['Close'].iloc[-1] if not hist.empty else None,
            "market_cap": info.get("marketCap"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "52_week_high": info.get("fiftyTwoWeekHigh"),
            "52_week_low": info.get("fiftyTwoWeekLow"),
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Stock not found: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
