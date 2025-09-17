import argparse
import pandas as pd
from timesfm_integration.timesfm_predict import run_timesfm_prediction

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-timesfm", action="store_true", help="Use TimesFM model for prediction")
    parser.add_argument("--data", type=str, default="data/price.csv", help="Path to input price data")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    if args.use-timesfm:
        print("Running TimesFM prediction...")
        forecast = run_timesfm_prediction(df)
        print(forecast.head())
    else:
        print("Running baseline model...")
        # TODO: integrate existing baseline methods

if __name__ == "__main__":
    main()
