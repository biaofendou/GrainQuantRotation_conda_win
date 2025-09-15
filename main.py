import argparse, os
from grainql.data_loader import load_daily_series_from_excel
from grainql.train import train_and_forecast
from grainql.decision_engine import greedy_schedule, backtest_schedule
from grainql.backtest import compare_strategies
import pandas as pd

def ensure_dirs():
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/57e08401-767e-479f-9a07-b8b80e6357df.xlsx')
    parser.add_argument('--crop', default='wheat', choices=['wheat','rice'])
    parser.add_argument('--model', default='lstm', choices=['lstm','transformer'])
    parser.add_argument('--window', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--total_tons', type=int, default=41200)
    parser.add_argument('--batch_tons', type=int, default=1000)
    args = parser.parse_args()

    ensure_dirs()
    print('Loading data...')
    series_map = load_daily_series_from_excel(args.data)
    if args.crop not in series_map:
        print('Crop not found in data. Available:', list(series_map.keys()))
        raise SystemExit(1)
    series = series_map[args.crop]
    print(f'Series length for {args.crop}:', len(series))

    print('Training and forecasting...')
    model, forecast = train_and_forecast(series, model_type=args.model, window=args.window, epochs=args.epochs)
    # save forecast as CSV with future dates
    last_date = series.index.max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=len(forecast), freq='D')
    forecast_series = pd.Series(forecast, index=future_dates)
    forecast_series.to_csv('results/forecast.csv', header=['predicted_price'])

    # Use historical series for scheduling (model forecast could be incorporated for forward scheduling)
    print('Scheduling rotations (greedy) using historical series...')
    schedule = greedy_schedule(series, args.total_tons, batch_tons=args.batch_tons)
    schedule.to_csv('results/schedule_historical.csv', index=False)
    bt = backtest_schedule(series, schedule)
    print('Historical schedule backtest:', bt)
    # Compare strategies
    comp = compare_strategies(series, args.total_tons, batch_tons=args.batch_tons)
    # save reports
    pd.DataFrame([comp['model']]).to_csv('results/compare_model.csv', index=False)
    pd.DataFrame([comp['baseline']]).to_csv('results/compare_baseline.csv', index=False)
    if not comp['schedule_model'].empty:
        comp['schedule_model'].to_csv('results/schedule_model.csv', index=False)
    if not comp['schedule_base'].empty:
        comp['schedule_base'].to_csv('results/schedule_baseline.csv', index=False)
    print('All results saved to results/')
