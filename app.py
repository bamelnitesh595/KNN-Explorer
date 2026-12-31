"""KNN Explorer — run with streamlit run app.py"""
import math
import streamlit as st
from matplotlib.figure import Figure

dataset = [(1, 2, "A"), (2, 3, "A"), (3, 3, "A"),
           (6, 5, "B"), (7, 7, "B"), (8, 6, "B")]


def scale(value, values):
    low, high = min(values), max(values)
    if low == high:
        return 0
    return (value - low) / (high - low)


def classify(x, y, k, metric, normalize):
    # Use only the training points to find each feature's range.
    xs = [a for a, b, label in dataset]
    ys = [b for a, b, label in dataset]
    if normalize:
        x, y = scale(x, xs), scale(y, ys)

    distances = []
    for a, b, label in dataset:
        if normalize:
            a, b = scale(a, xs), scale(b, ys)
        if metric == "Euclidean":
            d = math.sqrt((x-a)**2 + (y-b)**2)
        else:
            d = abs(x-a) + abs(y-b)
        distances.append((d, a, b, label))

    distances.sort()
    votes = {"A": 0, "B": 0}
    for d, a, b, label in distances[:k]:
        votes[label] += 1
    winner = max(votes, key=votes.get)
    return x, y, distances, votes, winner


# Streamlit reruns the script whenever a control changes.
st.set_page_config(page_title="KNN Explorer", page_icon="🔎")
st.title("KNN Explorer")
st.write("Move the star or change K to see which neighbours decide its class.")
left, right = st.columns(2)
x = left.number_input("Feature X", -100.0, 100.0, 4.0, 0.5)
y = right.number_input("Feature Y", -100.0, 100.0, 4.0, 0.5)
k = st.select_slider("Neighbours (K)", options=[1, 3, 5], value=3)
metric = st.radio("Distance", ["Euclidean", "Manhattan"], horizontal=True)
normalize = st.checkbox("Min-max normalisation", value=True)

qx, qy, rows, votes, winner = classify(x, y, k, metric, normalize)
st.subheader(f"Class {winner} · {votes[winner]} of {k} votes")
st.caption(f"A received {votes['A']} · B received {votes['B']} · "
           f"Vote support {votes[winner]/k:.2%}")
st.progress(votes[winner] / k)

# Draw in the same coordinates used for the distances.
fig = Figure(figsize=(6, 5), layout="constrained")
ax = fig.subplots()
ax.set_facecolor("#f6f9fc")
ax.set_axisbelow(True)
ax.grid(color="#dae3ed")
for d, a, b, label in rows[:k]:
    if metric == "Euclidean":
        ax.plot([qx, a], [qy, b], "--", color="#188065")
    else:
        ax.plot([qx, a, a], [qy, qy, b], "--", color="#188065")
    ax.scatter(a, b, s=310, facecolors="none", edgecolors="#188065", linewidths=2)

for label, color, shape in [("A", "#235ac9", "o"), ("B", "#c54136", "s")]:
    xs = [a for d, a, b, group in rows if group == label]
    ys = [b for d, a, b, group in rows if group == label]
    ax.scatter(xs, ys, color=color, marker=shape, s=90, label="Class "+label, zorder=3)
ax.scatter(qx, qy, marker="*", s=260, color="gold", edgecolors="black",
           label="Query", zorder=4)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3)
ax.set_aspect("equal", adjustable="datalim")
ax.margins(0.14)
ax.set_xlabel("Scaled X" if normalize else "Feature X")
ax.set_ylabel("Scaled Y" if normalize else "Feature Y")
st.pyplot(fig)
st.caption("Green rings mark the voters. Distances are rounded only for display.")
with st.expander("Check all six distances"):
    st.table([{"Rank": i, "Class": group, "X": round(a, 3), "Y": round(b, 3),
               "Distance": round(d, 4), "Votes": "Yes" if i <= k else "No"}
              for i, (d, a, b, group) in enumerate(rows, 1)])
    st.write("Equal distances are sorted by X, then Y. Odd K prevents a voting tie between two classes.")
with st.expander("Try a live demo"):
    st.write("Set X to 5 and Y to 4. Choose Euclidean and turn normalisation off. "
             "Change K from 1 to 3 to 5. The closest point is B, but the closest three vote A. "
             "With five neighbours, B wins again.")
    st.write("Vote support measures agreement among neighbours. To measure accuracy we would need labelled test examples.")
    st.table([{"X": a, "Y": b, "Class": group} for a, b, group in dataset])
