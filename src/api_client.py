"""
Polymarket API client for fetching market data
"""
import requests
from typing import List, Dict, Any
import os
from dotenv import load_dotenv

load_dotenv()


class PolymarketClient:
    """Client for interacting with Polymarket API"""
    
    def __init__(self):
        self.base_url = os.getenv("POLYMARKET_API_BASE_URL", "https://clob.polymarket.com")
        self.gamma_base_url = os.getenv("POLYMARKET_GAMMA_BASE_URL", "https://gamma-api.polymarket.com")
        self.api_key = os.getenv("POLYMARKET_API_KEY")
        self.api_secret = os.getenv("POLYMARKET_API_SECRET")
        self.api_passphrase = os.getenv("POLYMARKET_API_PASSPHRASE")
    
    def test_connection(self) -> bool:
        """Test connectivity to public Polymarket CLOB endpoints"""
        try:
            response = requests.get(f"{self.base_url}/markets", timeout=10)
            return response.status_code == 200
        except Exception as e:
            print(f"Connection test failed: {e}")
            return False
    
    def get_markets(self, filter_params: Dict[str, Any] = None) -> List[Dict]:
        """Fetch markets from Polymarket CLOB with cursor pagination."""
        filter_params = filter_params or {}

        per_page = int(filter_params.pop("limit", 100))
        max_pages = int(filter_params.pop("max_pages", 10))
        max_markets = int(filter_params.pop("max_markets", 5000))

        markets: List[Dict[str, Any]] = []
        next_cursor = None

        for _ in range(max_pages):
            params = {"limit": per_page}
            params.update(filter_params)
            if next_cursor:
                params["next_cursor"] = next_cursor

            response = requests.get(f"{self.base_url}/markets", params=params, timeout=20)
            response.raise_for_status()

            payload = response.json()
            page_data = payload.get("data", [])
            markets.extend(page_data)

            if len(markets) >= max_markets:
                markets = markets[:max_markets]
                break

            next_cursor = payload.get("next_cursor")
            if not next_cursor:
                break

        return markets
    
    def get_market_data(self, market_id: str) -> Dict:
        """Get detailed data for a specific market by condition ID."""
        response = requests.get(f"{self.base_url}/markets/{market_id}", timeout=20)
        response.raise_for_status()
        return response.json()
    
    def get_order_book(self, market_id: str) -> Dict:
        """Get order book for a token ID."""
        response = requests.get(f"{self.base_url}/book", params={"token_id": market_id}, timeout=20)
        response.raise_for_status()
        return response.json()

    def get_gamma_markets(self, filter_params: Dict[str, Any] = None) -> List[Dict]:
        """Fetch markets from the Gamma Markets API with offset pagination."""
        filter_params = filter_params or {}

        per_page = int(filter_params.pop("limit", 500))
        max_pages = int(filter_params.pop("max_pages", 10))
        max_markets = int(filter_params.pop("max_markets", 10000))

        markets: List[Dict[str, Any]] = []
        offset = int(filter_params.pop("offset", 0))

        for _ in range(max_pages):
            params = {"limit": per_page, "offset": offset}
            params.update(filter_params)

            response = requests.get(f"{self.gamma_base_url}/markets", params=params, timeout=30)
            response.raise_for_status()

            page_data = response.json()
            if not page_data:
                break

            markets.extend(page_data)
            if len(markets) >= max_markets:
                markets = markets[:max_markets]
                break

            if len(page_data) < per_page:
                break

            offset += per_page

        return markets
