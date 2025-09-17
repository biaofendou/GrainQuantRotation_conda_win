# GrainQuantRotation + TimesFM Patch

This project extends **GrainQuantRotation** with **TimesFM integration** for grain price forecasting.

## Usage

```bash
pip install -r requirements.txt

# Run baseline
python main.py --data data/price.csv

# Run TimesFM
python main.py --data data/price.csv --use-timesfm
```
