'''Подготовка примеров CSV с прогнозами из готового Pipeline.'''

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import read_s3_csv, split_snapshots
from src.pipeline import FEATURES


ROOT = Path(__file__).resolve().parents[1]


def export_sample(model, sample: pd.DataFrame, output_path: Path) -> None:
    predictions = model.predict(sample[FEATURES])
    if not np.isfinite(predictions).all():
        raise ValueError('Модель вернула некорректные числовые прогнозы')

    export = pd.DataFrame({
        'sample_id': range(1, len(sample) + 1),
        'snapshot_date': sample['snapshot_date'].to_numpy(),
        'predicted_price_gbp': np.round(predictions, 2),
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(output_path, index=False)
    print(f'Сохранено: {output_path} ({len(export)} строк)')


def main() -> None:
    parser = argparse.ArgumentParser(description='Экспорт предсказаний для Streamlit')
    parser.add_argument('--sample-size', type=int, default=500)
    args = parser.parse_args()

    if args.sample_size < 1:
        parser.error('--sample-size должен быть больше нуля')

    model_path = ROOT / 'artifacts' / 'model.pkl'
    if not model_path.exists():
        raise FileNotFoundError(
            f'Не найдена модель: {model_path}. '
            'Сначала обучите её командой python -m src.train'
        )

    with model_path.open('rb') as file:
        model = pickle.load(file)  # Загружаем только нашу собственную модель.

    df = read_s3_csv()
    _, june, september = split_snapshots(df)

    for name, frame in [('june', june), ('september', september)]:
        sample = frame.sample(n=min(len(frame), args.sample_size), random_state=42)
        export_sample(model, sample, ROOT / 'examples' / f'predictions_{name}.csv')


if __name__ == '__main__':
    main()
