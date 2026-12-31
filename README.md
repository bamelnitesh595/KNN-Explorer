# KNN Explorer

How can a point be closest to class B but end up in class A? This interactive Python app lets you inspect every vote in a two-class K-nearest neighbours classifier.

![Decision regions with a query at (4, 4) and three neighbours](example.png)

## Try it

1. Reset the training data. Set X to 5 and Y to 4, choose Euclidean distance and turn off normalisation.
2. Move K from 1 to 3 to 5. The prediction changes from B to A to B. Open the distance table to see why.
3. Set K to 3. Add a B point at (5, 4) and watch the prediction change. Reset to remove your edits.

## How it works

- Python computes straight-line (Euclidean) or horizontal plus vertical (Manhattan) distance. No classifier library is used.
- Optional min-max scaling uses the training range of each feature for both training points and the query. A query outside that range can fall outside [0, 1].
- Sort by distance, then X and Y for equal distances. Count the first K labels. With two classes and odd K, one class always wins.
- Matplotlib colours an 81 × 81 grid using the same vote function. The boundary is approximate. The query is classified directly.
- Streamlit keeps added points in session state. The six starting points are illustrative. Vote support measures neighbour agreement, not test accuracy.

## Run locally

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
