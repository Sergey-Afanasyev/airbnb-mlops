'''Анализ распределения предсказанной стоимости аренды Airbnb.'''

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / 'examples'
PREDICTION_COLUMNS = (
    'predicted_price_gbp',
    'predicted_price',
    'prediction',
    'y_pred',
)


@st.cache_data(show_spinner=False)
def read_csv(source) -> pd.DataFrame:
    return pd.read_csv(source)


def prediction_series(df: pd.DataFrame, name: str, key: str) -> pd.Series:
    if df.empty or df.columns.empty:
        st.error(f'Выборка «{name}» пуста или не содержит столбцов.')
        st.stop()

    columns = df.columns.tolist()
    recommended = next((column for column in PREDICTION_COLUMNS if column in columns), None)
    if recommended is None:
        numeric_columns = df.select_dtypes(include='number').columns.tolist()
        recommended = numeric_columns[0] if numeric_columns else columns[0]

    column = st.selectbox(
        f'Столбец с прогнозом - {name}',
        options=columns,
        index=columns.index(recommended),
        key=key,
    )

    series = pd.to_numeric(df[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
    missing = int(series.isna().sum())
    series = series.dropna().astype(float)

    if series.empty:
        st.error(f'В колонке «{column}» выборки «{name}» нет числовых предсказаний.')
        st.stop()
    if missing:
        st.warning(f'В выборке «{name}» пропущено {missing} строк без числового прогноза.')

    return series.reset_index(drop=True)


def describe_predictions(values: pd.Series, name: str) -> dict:
    return {
        'Выборка': name,
        'Объектов': len(values),
        'Среднее, £': values.mean(),
        'Медиана, £': values.median(),
        'Ст. отклонение, £': values.std(ddof=0),
        'P10, £': values.quantile(0.10),
        'P90, £': values.quantile(0.90),
        'P95, £': values.quantile(0.95),
    }


st.set_page_config(page_title='Airbnb · Анализ предсказаний', layout='wide')
st.title('Airbnb London · Анализ предсказаний')
st.caption('Сравнение распределений прогнозируемой стоимости аренды, GBP за ночь')

st.markdown(
    'Загрузите два CSV с предсказаниями. Если файлы не загружены, '
    'приложение использует подготовленные примеры из папки `examples/`.'
)

left, right = st.columns(2)
with left:
    baseline_upload = st.file_uploader('Базовая выборка (CSV)', type='csv', key='baseline')
with right:
    new_upload = st.file_uploader('Новая выборка (CSV)', type='csv', key='new')

baseline_example = EXAMPLES / 'predictions_june.csv'
new_example = EXAMPLES / 'predictions_september.csv'
baseline_source = baseline_upload if baseline_upload is not None else (baseline_example if baseline_example.exists() else None)
new_source = new_upload if new_upload is not None else (new_example if new_example.exists() else None)

if baseline_source is None or new_source is None:
    st.info(
        'Для первого запуска создайте CSV командой '
        '`python -m scripts.export_predictions` из корня проекта '
        'или загрузите два собственных CSV через поля выше.'
    )
    st.stop()

try:
    baseline_df = read_csv(baseline_source)
    new_df = read_csv(new_source)
except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
    st.error(f'Не удалось прочитать CSV: {exc}')
    st.stop()

if baseline_upload is None or new_upload is None:
    st.caption('Там, где файл не загружен, используются локальные примеры из `examples/`.')

left, right = st.columns(2)
with left:
    baseline = prediction_series(baseline_df, 'базовая', 'baseline_column')
with right:
    new = prediction_series(new_df, 'новая', 'new_column')

st.divider()
col1, col2, col3, col4 = st.columns(4)
col1.metric('Объектов в базовой', f'{len(baseline):,}'.replace(',', ' '))
col2.metric('Объектов в новой', f'{len(new):,}'.replace(',', ' '))
col3.metric('Медиана базовой', f'£{baseline.median():,.2f}')
col4.metric(
    'Медиана новой',
    f'£{new.median():,.2f}',
    delta=f'£{new.median() - baseline.median():+,.2f}',
    delta_color='off',
)

st.subheader('Описательные статистики')
summary = pd.DataFrame([
    describe_predictions(baseline, 'Базовая'),
    describe_predictions(new, 'Новая'),
]).set_index('Выборка')
st.dataframe(
    summary.style.format({
        'Объектов': '{:,.0f}',
        **{column: '{:,.2f}' for column in summary.columns if column != 'Объектов'},
    }),
    use_container_width=True,
)

st.subheader('Распределения прогнозируемой стоимости')
upper_percentile = st.slider(
    'Верхний процентиль для визуализаций',
    min_value=90,
    max_value=100,
    value=99,
    help='Ограничение применяется только к графикам, не к статистикам выше.',
)

plot_df = pd.concat([
    pd.DataFrame({'Прогноз, £': baseline, 'Выборка': 'Базовая'}),
    pd.DataFrame({'Прогноз, £': new, 'Выборка': 'Новая'}),
], ignore_index=True)
upper_limit = plot_df['Прогноз, £'].quantile(upper_percentile / 100)
plot_df = plot_df.loc[plot_df['Прогноз, £'] <= upper_limit]

histogram = px.histogram(
    plot_df,
    x='Прогноз, £',
    color='Выборка',
    barmode='overlay',
    nbins=45,
    opacity=0.65,
    title='Распределение предсказаний',
)
histogram.update_layout(yaxis_title='Количество объявлений', legend_title_text='Выборка')
st.plotly_chart(histogram, use_container_width=True)

boxplot = px.box(
    plot_df,
    x='Выборка',
    y='Прогноз, £',
    color='Выборка',
    points=False,
    title='Сравнение медианы и разброса предсказаний',
)
boxplot.update_layout(showlegend=False)
st.plotly_chart(boxplot, use_container_width=True)

if upper_percentile < 100:
    st.caption(
        f'На графиках показаны прогнозы не выше {upper_percentile}-го процентиля '
        'объединённой выборки. Статистики рассчитаны по всем числовым предсказаниям.'
    )

with st.expander('Посмотреть первые строки загруженных CSV'):
    tab_baseline, tab_new = st.tabs(['Базовая выборка', 'Новая выборка'])
    with tab_baseline:
        st.dataframe(baseline_df.head(20), use_container_width=True)
    with tab_new:
        st.dataframe(new_df.head(20), use_container_width=True)

st.caption(
    'Сравнение распределений не является оценкой качества модели: '
    'для расчёта MAE, RMSE или R² потребовались бы фактические цены.'
)
