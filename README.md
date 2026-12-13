# Gram-Schmidt Orthogonalizer

A small Streamlit interface for the NumPy-based modified Gram-Schmidt implementation in `gram_schmidt.py`.

## Run locally

Use the project's virtual environment or another Python environment:

```bash
uv venv
uv pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Then open the local URL printed by Streamlit.

## Input format

Enter one vector per line. Coordinates may be separated by spaces or commas:

```text
1 4 -1 0
1 0 1 3
```

The existing basis is optional, but it must already be mutually orthogonal. New vectors that are zero or linearly dependent are skipped and reported.

## Deploy publicly

Push the project to a GitHub repository, then deploy `app.py` with [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud). The platform installs the packages listed in `requirements.txt`.
