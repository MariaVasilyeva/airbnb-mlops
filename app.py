import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px


# Настройка страницы
st.set_page_config(
    page_title="Airbnb Price Prediction Dashboard",
    page_icon="🏠",
    layout="wide",
)

# Заголовок
st.title("🏠 Airbnb Price Prediction Dashboard")

st.markdown(
    "Анализ и сравнение распределений прогнозируемых "
    "цен на жильё Airbnb."
)

# Боковая панель
st.sidebar.header("Загрузка данных")

baseline_file = st.sidebar.file_uploader(
    "Базовая выборка (Baseline)",
    type="csv",
    key="baseline",
)

current_file = st.sidebar.file_uploader(
    "Новая выборка (Current)",
    type="csv",
    key="current",
)

# Проверка загрузки файлов
if baseline_file is None or current_file is None:
    st.info("Загрузите два CSV-файла в боковой панели.")
    st.stop()

# Чтение данных
baseline = pd.read_csv(baseline_file)
current = pd.read_csv(current_file)

# Проверка входных данных
for name, df in [("Baseline", baseline), ("Current", current)]:

    if df.empty:
        st.error(f"{name}: загруженный файл не содержит данных.")
        st.stop()

    if "prediction" not in df.columns:
        st.error(f"{name}: отсутствует столбец prediction.")
        st.stop()

    df["prediction"] = pd.to_numeric(
        df["prediction"], errors="coerce"
    )

    if not np.isfinite(df["prediction"]).all():
        st.error(f"{name}: обнаружены некорректные предсказания.")
        st.stop()

# Основные показатели
st.subheader("Ключевые показатели")

st.caption(
    "Значения новой выборки (Current) и изменения "
    "относительно базовой выборки (Baseline)."
)

col1, col2, col3, col4, col5 = st.columns(5)

base = baseline["prediction"]
curr = current["prediction"]


col1.metric(
    "Количество объектов",
    f"{len(curr)}",
    delta=len(curr) - len(base),
    delta_color="off",
)

col2.metric(
    "Средняя цена",
    f"{curr.mean():.2f}",
    delta=f"{curr.mean() - base.mean():+.2f}",
    delta_color="off",
)

col3.metric(
    "Медианная цена",
    f"{curr.median():.2f}",
    delta=f"{curr.median() - base.median():+.2f}",
    delta_color="off",
)

col4.metric(
    "Станд. отклонение",
    f"{curr.std():.2f}",
    delta=f"{curr.std() - base.std():+.2f}",
    delta_color="off",
)

col5.metric(
    "95-й процентиль",
    f"{curr.quantile(0.95):.2f}",
    delta=f"{curr.quantile(0.95) - base.quantile(0.95):+.2f}",
    delta_color="off",
)

st.divider()

# Сравнение распределений
st.subheader("Сравнение распределений предсказаний")

# Объединение выборок для визуализации
comparison = pd.concat([
    baseline[["prediction"]].assign(sample="Baseline"),
    current[["prediction"]].assign(sample="Current"),
], ignore_index=True)

# Цветовая схема
colors = {
    "Baseline": "#636EFA",
    "Current": "#EF553B",
}

# Вкладки с визуализациями
tab1, tab2 = st.tabs([
    "Гистограмма",
    "Boxplot",
])

with tab1:

    fig_hist = px.histogram(
        comparison,
        x="prediction",
        color="sample",
        color_discrete_map=colors,
        nbins=50,
        barmode="overlay",
        opacity=0.6,
        histnorm="percent",
        labels={
            "prediction": "Прогнозируемая цена",
            "sample": "Выборка",
        },
    )

    fig_hist.update_layout(
        yaxis_title="Доля объявлений, %",
        height=450,
    )

    zoom = st.checkbox(
        "Показать распределение до 99-го процентиля",
        value=True,
    )

    if zoom:
        upper_limit = comparison["prediction"].quantile(0.99)

        fig_hist.update_xaxes(
            range=[0, upper_limit]
        )

        st.caption(
            f"Верхняя граница отображения: {upper_limit:.2f}. "
            "Статистики рассчитаны по полной выборке."
        )

    

    st.plotly_chart(fig_hist, width="stretch")

with tab2:

    fig_box = px.box(
        comparison,
        x="sample",
        y="prediction",
        color="sample",
        color_discrete_map=colors,
        points="outliers",
        labels={
            "prediction": "Прогнозируемая цена",
            "sample": "Выборка",
        },
    )

    fig_box.update_layout(
        height=450,
        showlegend=False,
    )

    st.plotly_chart(fig_box, width="stretch")

st.divider()

# Оценка качества модели
if "price" in baseline.columns and "price" in current.columns:

    st.subheader("Качество предсказаний модели")

    def calculate_metrics(df):
        actual = pd.to_numeric(df["price"], errors="coerce")
        predicted = df["prediction"]

        valid = np.isfinite(actual)

        if not valid.any():
            return None

        errors = actual[valid] - predicted[valid]

        return {
            "MAE": np.abs(errors).mean(),
            "RMSE": np.sqrt((errors ** 2).mean()),
        }

    baseline_metrics = calculate_metrics(baseline)
    current_metrics = calculate_metrics(current)

    if baseline_metrics is not None and current_metrics is not None:

        col1, col2 = st.columns(2)

        col1.metric(
            "MAE",
            f"{current_metrics['MAE']:.2f}",
            delta=f"{current_metrics['MAE'] - baseline_metrics['MAE']:+.2f}",
            delta_color="inverse",
        )

        col2.metric(
            "RMSE",
            f"{current_metrics['RMSE']:.2f}",
            delta=f"{current_metrics['RMSE'] - baseline_metrics['RMSE']:+.2f}",
            delta_color="inverse",
        )

        st.caption(
            "Чем ниже значения MAE и RMSE, тем точнее "
            "предсказания модели."
        )

    else:
        st.warning("Недостаточно корректных фактических значений.")

    st.divider()

# Предварительный просмотр
st.subheader("Загруженные данные")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Baseline")
    st.dataframe(baseline.head())

with col2:
    st.markdown("### Current")
    st.dataframe(current.head())