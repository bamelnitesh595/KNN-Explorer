"""KNN Explorer — run with streamlit run app.py"""
import math
import streamlit as st
from matplotlib.figure import Figure

original = [(1, 2, "A"), (2, 3, "A"), (3, 3, "A"),
           (6, 5, "B"), (7, 7, "B"), (8, 6, "B")]


def scale(value, values):
    low, high = min(values), max(values)
    if low == high:
        return 0
    return (value - low) / (high - low)


def classify(x, y, k, metric, normalize, dataset):
    # Use only the training points to find each feature's range.
    xs = [a for a, b, label in dataset]
    ys = [b for a, b, label in dataset]
    if normalize:
        x, y = scale(x, xs), scale(y, ys)

    points = []
    for a, b, label in dataset:
        if normalize:
            a, b = scale(a, xs), scale(b, ys)
        points.append((a, b, label))
    rows, votes, winner = vote(x, y, points, k, metric)
    return x, y, rows, votes, winner


def vote(x, y, points, k, metric):
    distances = []
    for a, b, label in points:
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
    return distances, votes, winner


# Streamlit reruns the script whenever a control changes.
st.set_page_config(page_title="KNN Explorer", page_icon="🔎")
st.title("KNN Explorer")
st.write("Move the star or change K to see which neighbours decide its class.")
if "points" not in st.session_state:
    st.session_state.points = original.copy()
dataset = st.session_state.points

with st.expander("Experiment with training points"):
    st.caption("Add up to 24 points for this session. Reset restores the original six.")
    with st.form("add"):
        px = st.number_input("Training X", -100., 100., 5., 0.5)
        py = st.number_input("Training Y", -100., 100., 4., 0.5)
        group = st.radio("Known class", ["A", "B"], horizontal=True)
        if st.form_submit_button("Add point"):
            if len(dataset) >= 30:
                st.warning("Reset to add more points.")
            elif any((a,b) == (px,py) for a,b,label in dataset):
                st.warning("These coordinates already have a label.")
            else:
                dataset.append((px, py, group))
    if st.button("Reset training data"):
        dataset[:] = original
    st.table([{"X": a, "Y": b, "Class": label} for a,b,label in dataset])

left, right = st.columns(2)
x = left.number_input("Feature X", -100.0, 100.0, 4.0, 0.5)
y = right.number_input("Feature Y", -100.0, 100.0, 4.0, 0.5)
k = st.select_slider("Neighbours (K)", options=[1, 3, 5], value=3)
metric = st.radio("Distance", ["Euclidean", "Manhattan"], horizontal=True)
normalize = st.checkbox("Min-max normalisation", value=True)

qx, qy, rows, votes, winner = classify(x, y, k, metric, normalize, dataset)
st.subheader(f"Class {winner} · {votes[winner]} of {k} votes")
st.caption(f"A received {votes['A']} · B received {votes['B']} · "
           f"Vote support {votes[winner]/k:.2%}")
st.progress(votes[winner] / k)

# Draw in the same coordinates used for the distances.
fig = Figure(figsize=(6, 5), layout="constrained")
ax = fig.subplots()
if st.checkbox("Show decision regions", value=True):
    # Reuse the same voting function at each location on a small grid.
    points = [(a,b,label) for d,a,b,label in rows]
    xs = [a for a,b,label in points] + [qx]
    ys = [b for a,b,label in points] + [qy]
    side = 1.25 * max(max(xs)-min(xs), max(ys)-min(ys))
    def grid(values):
        center = (min(values)+max(values))/2
        return [center + side*(i/80 - 0.5) for i in range(81)]
    gx, gy = grid(xs), grid(ys)
    region = []
    for v in gy:
        line = []
        for u in gx:
            _, _, result = vote(u, v, points, k, metric)
            line.append(1 if result == "B" else 0)
        region.append(line)
    ax.contourf(gx, gy, region, levels=[-0.5,0.5,1.5],
                colors=["#dfebff","#ffe6db"], zorder=-2)
    if min(map(min,region)) != max(map(max,region)):
        ax.contour(gx, gy, region, levels=[0.5], colors="#635771", linewidths=1)
    ax.set_xlim(gx[0],gx[-1])
    ax.set_ylim(gy[0],gy[-1])
    st.caption("Blue predicts A. Peach predicts B. The boundary is approximate. The star uses exact voting.")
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
ax.set_aspect("equal", adjustable="box")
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
    st.write("Reset training data first. Set X to 5 and Y to 4. Choose Euclidean and turn normalisation off. "
             "Change K from 1 to 3 to 5. The closest point is B, but the closest three vote A. "
             "With five neighbours, B wins again.")
    st.write("Vote support measures agreement among neighbours. To measure accuracy we would need labelled test examples.")

