from src.data.fetch_carbon import fetch_carbon_history

SANDBOX_API_KEY = "nFZndjE5WeP2Dr29Htkx"


if __name__ == "__main__":
    df = fetch_carbon_history(zone="DE", hours=24 * 7, api_key=SANDBOX_API_KEY)
    print(df.head())
    print(df.tail())