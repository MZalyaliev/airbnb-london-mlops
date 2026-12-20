import csv
import re
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


PREDICTIONS = Path(__file__).parent / "predictions"
COLORS = ["#18786F", "#DC693A"]


def csv_separator(data):
    for sep in (",", ";"):
        data.seek(0)
        reader = csv.reader(data, delimiter=sep, skipinitialspace=True)
        header = next((row for row in reader if any(field.strip() for field in row)), [])
        if len(header) > 1 and "price_gbp" in map(str.strip, header):
            return sep
    return ";"


def read_predictions(file):
    raw = file.read_bytes() if isinstance(file, Path) else file.getvalue()
    if re.search(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", raw):
        raise ValueError("В файле есть управляющие символы. Сохраните его заново в формате CSV.")

    data = StringIO(raw.decode("utf-8-sig"), newline="")
    sep = csv_separator(data)
    data.seek(0)
    rows = pd.read_csv(data, sep=sep, header=None, dtype=str)
    columns = pd.Index(rows.iloc[0].fillna("").str.strip())
    duplicates = columns[columns.duplicated()].unique()
    if len(duplicates):
        name = duplicates[0] or "без названия"
        raise ValueError(f"Столбец {name} встречается несколько раз.")

    df = rows.iloc[1:].copy()
    df.columns = columns
    if df.empty:
        raise ValueError("В файле нет строк с прогнозами.")
    if "price_gbp" not in df:
        raise ValueError("Отсутствует столбец price_gbp.")
    if "room_type" in df:
        df["room_type"] = df["room_type"].fillna("").str.strip().replace("", "Не указан")

    limits = np.finfo(float)
    for column in ("price_gbp", "price"):
        if column in df:
            text = df[column].str.replace(",", ".", regex=False)
            values = pd.to_numeric(text, errors="coerce").astype(float)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"В столбце {column} нужны положительные числа.")
            if values.max() > np.sqrt(limits.max / len(df)) or values.min() < np.sqrt(limits.tiny):
                raise ValueError(f"В столбце {column} есть значения вне диапазона расчёта.")
            df[column] = values
    return df


def load_sample(file, label):
    try:
        return read_predictions(file)
    except FileNotFoundError:
        message = "Файл не найден. Загрузите свой CSV."
    except pd.errors.EmptyDataError:
        message = "Файл пуст."
    except (csv.Error, pd.errors.ParserError):
        message = (
            "Проверьте разделители и кавычки в CSV. "
            "Для цен с десятичной запятой разделяйте столбцы точкой с запятой."
        )
    except UnicodeDecodeError:
        message = "Сохраните CSV в кодировке UTF-8."
    except ValueError as error:
        message = str(error)

    st.error(f"{label}. {message}")


def metrics(df):
    actual, predicted = df["price"], df["price_gbp"]
    r2 = np.nan
    if actual.nunique() > 1:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            r2 = r2_score(actual, predicted, force_finite=False)
    return {
        "MAE, £": mean_absolute_error(actual, predicted),
        "RMSE, £": root_mean_squared_error(actual, predicted),
        "R2": r2 if np.isfinite(r2) else np.nan,
    }


def round_table(frame, digits):
    return frame.map(lambda x: round(x, digits) if np.isfinite(x) else np.nan)


def histogram(samples):
    low = min(values.min() for values in samples.values())
    high = max(values.max() for values in samples.values())
    if np.isclose(low, high, rtol=1e-10, atol=0):
        low, high = low * 0.95, high * 1.05
    grid = np.geomspace(low, high, 65)
    edges, middle = grid[::2], grid[1::2]
    bounds = [(edges[:-1], middle), (middle, edges[1:])]
    fig = go.Figure()
    for (name, values), color, (left, right) in zip(samples.items(), COLORS, bounds):
        counts, _ = np.histogram(values, bins=edges)
        fig.add_bar(
            name=name, x=(left + right) / 2, width=right - left,
            y=counts / len(values), marker_color=color,
            customdata=np.column_stack([edges[:-1], edges[1:]]),
            hovertemplate="£%{customdata[0]:.2f} – £%{customdata[1]:.2f}<br>%{y:.2%}",
        )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="Цена за ночь, £", type="log",
                     minorloglabels="complete", tickangle=-35)
    fig.update_yaxes(title="Доля объявлений", tickformat=".0%")
    return fig


def price_boxplot(samples):
    fig = go.Figure()
    for (name, values), color in zip(samples.items(), COLORS):
        fig.add_box(
            y=values, name=name, width=0.49, marker_color=color,
            marker_size=4, marker_opacity=0.55, hoveron="points",
            hovertemplate="<b>%{fullData.name}</b><br>£%{y:,.2f}<extra></extra>",
        )

    for (name, values), color in zip(samples.items(), COLORS):
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="hazen")
        spread = 1.5 * (q3 - q1)
        inside = values[values.between(q1 - spread, q3 + spread)]
        low, high = min(q1, inside.min()), max(q3, inside.max())
        fig.add_bar(
            x=[name], base=[low], y=[high - low], width=0.49,
            marker_color="rgba(0,0,0,0)", marker_line_width=0,
            hoverlabel_bordercolor=color,
            hovertemplate=f"<b>{name}</b><br>Медиана <b>£{median:,.2f}</b><extra></extra>",
        )

    fig.update_yaxes(type="log", title="Цена за ночь, £", minorloglabels="complete")
    fig.update_layout(
        showlegend=False, hovermode="closest", barmode="overlay",
        hoverlabel=dict(bgcolor="white", font_color="#253347", font_size=12, align="left"),
    )
    return fig


def show_chart(fig):
    fig.update_layout(
        height=370, margin=dict(t=75, b=10, l=10, r=10),
        legend=dict(title=None, orientation="h", y=1, yanchor="bottom"),
    )
    st.plotly_chart(fig, width="stretch")


st.set_page_config(page_title="Airbnb London", layout="wide")
st.title("Airbnb London:")
st.html("""
<style>
[data-testid="stFileUploaderDropzoneInstructions"] div > span,
[data-testid="stFileUploaderDropzone"] button {
    font-size: 0;
}
[data-testid="stFileUploaderDropzoneInstructions"] div > span:first-child::after {
    content: "Перетащите файл";
    font-size: 1rem;
}
[data-testid="stFileUploaderDropzoneInstructions"] div > span:last-child::after {
    content: "CSV до MAX_SIZE МБ";
    font-size: 0.875rem;
}
[data-testid="stFileUploaderDropzone"] button::after {
    content: "Прикрепить файл";
    font-size: 0.875rem;
}
</style>
""".replace("MAX_SIZE", str(st.get_option("server.maxUploadSize"))))

with st.expander("Загрузить свои CSV:"):
    fields = "Должен быть столбец price_gbp, price и room_type - по желанию"
    left, right = st.columns(2)
    with left:
        base_file = st.file_uploader("Базовая выборка (июнь 2026):", type="csv", help=fields)
    with right:
        new_file = st.file_uploader("Новая выборка (сентябрь 2026):", type="csv", help=fields)

base = load_sample(base_file if base_file is not None else PREDICTIONS / "base.csv", "Базовая выборка")
new = load_sample(new_file if new_file is not None else PREDICTIONS / "new.csv", "Новая выборка")
if base is None or new is None:
    st.stop()

base_name = "Июнь" if base_file is None else "Базовая"
new_name = "Сентябрь" if new_file is None else "Новая"

samples = {base_name: base["price_gbp"], new_name: new["price_gbp"]}
left, middle, right = st.columns(3, border=True)
left.metric("Объявления:", f"{len(new):,}".replace(",", " "), len(new) - len(base) or None)
for column, label, stat in [(middle, "Средняя цена", "mean"), (right, "Медиана", "median")]:
    value = new["price_gbp"].agg(stat)
    change = round(float(value - base["price_gbp"].agg(stat)), 2)
    delta = f"{change:+.2f} £" if change else None
    column.metric(f"{label}:", f"£{value:.2f}", delta)

left, right = st.columns([3, 2])
left.subheader("Распределение цен:")
right.subheader("Разброс цен:")
with st.container(horizontal_alignment="center"):
    st.caption("На обоих графиках цены показаны в логарифмической шкале", width="content")

left, right = st.columns([3, 2])
with left:
    show_chart(histogram(samples))
with right:
    show_chart(price_boxplot(samples))

by_room = "room_type" in base and "room_type" in new
if by_room:
    left, right = st.columns(2)
else:
    left = st.container()

with left:
    st.subheader("Квантили цен:")
    levels = [10, 25, 50, 75, 90, 95]
    quantiles = pd.DataFrame({name: values.quantile(np.array(levels) / 100)
                              for name, values in samples.items()})
    quantiles.index = [f"P{level}" for level in levels]
    fig = px.line(quantiles, markers=True, color_discrete_sequence=COLORS)
    fig.update_traces(hovertemplate="£%{y:.2f}")
    fig.update_layout(hovermode="x unified", xaxis_title=None, yaxis_title="Цена за ночь, £")
    show_chart(fig)

if by_room:
    with right:
        st.subheader("Цена по типу жилья:")
        rooms = pd.concat([base.assign(sample=base_name), new.assign(sample=new_name)])
        means = rooms.groupby(["sample", "room_type"], as_index=False)["price_gbp"].mean()
        fig = px.bar(means, x="room_type", y="price_gbp", color="sample", barmode="group",
                     category_orders={"sample": list(samples)}, color_discrete_sequence=COLORS)
        fig.update_traces(hovertemplate="£%{y:.2f}")
        fig.update_xaxes(tickangle=-25)
        fig.update_layout(hovermode="x unified", xaxis_title=None, yaxis_title="Средняя за ночь, £")
        show_chart(fig)

st.subheader("Статистика прогнозов:")
stats = pd.DataFrame({name: values.describe(percentiles=[.05, .25, .50, .75, .95])
                      for name, values in samples.items()})
stats.index = ["Объявления", "Средняя, £", "Стандартное отклонение, £", "Минимум, £",
               "P5, £", "P25, £", "Медиана, £", "P75, £", "P95, £", "Максимум, £"]
stats["Изменение, %"] = (stats[new_name] / stats[base_name].replace(0, np.nan) - 1) * 100
st.dataframe(
    round_table(stats, 2), width="stretch", height=390,
    column_config={"_index": st.column_config.TextColumn("Показатель", width=220)},
)

if "price" in base and "price" in new:
    st.subheader("Качество прогнозов:")
    scores = pd.DataFrame({base_name: metrics(base), new_name: metrics(new)})
    scores["Изменение"] = scores[new_name] - scores[base_name]
    st.dataframe(round_table(scores, 3), width="stretch")
