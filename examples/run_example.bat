@echo off
REM Activate conda env before running: conda activate grain_quant_env
echo Running for wheat...
python main.py --crop wheat --model lstm --window 30 --epochs 10 --total_tons 41200 --batch_tons 1000
echo Running for rice...
python main.py --crop rice --model transformer --window 30 --epochs 10 --total_tons 24100 --batch_tons 1000
pause
