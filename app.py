from contextlib import redirect_stdout
from io import StringIO
import warnings

import numpy as np
import streamlit as st

from gram_schmidt import gram_schmidt, is_orthogonal


st.set_page_config(
    page_title="Gram-Schmidt Orthogonalizer",
    page_icon="⊥",
    layout="wide",
)


DEFAULT_BASIS = """1 4 -1 0
1 0 1 3"""
DEFAULT_NEW_VECTORS = """0 0 1 0
0 0 0 1"""


def parse_vectors(text: str, label: str, required: bool = True) -> list[np.ndarray]:
    """Parse one vector per line, accepting spaces or commas between entries."""
    vectors = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            values = [float(value) for value in line.replace(",", " ").split()]
        except ValueError as exc:
            raise ValueError(
                f"{label}, line {line_number} contains a non-numeric value."
            ) from exc
        if not values:
            raise ValueError(f"{label}, line {line_number} is empty.")
        vectors.append(np.array(values, dtype=float))

    if required and not vectors:
        raise ValueError(f"{label} must contain at least one vector.")
    return vectors


def format_vector(vector: np.ndarray) -> str:
    return np.array2string(
        vector,
        precision=6,
        suppress_small=True,
        separator=", ",
    )


def render_vectors(vectors: list[np.ndarray], start_index: int = 1) -> None:
    if not vectors:
        st.info("No independent vectors were produced.")
        return

    output = "\n".join(
        f"v{index} = {format_vector(vector)}"
        for index, vector in enumerate(vectors, start=start_index)
    )
    st.code(output, language="text")


st.title("Gram-Schmidt Orthogonalizer")
st.write(
    "Enter one vector per line to orthogonalize new vectors against each other "
    "and an optional existing orthogonal basis."
)

with st.expander("Input format and algorithm", expanded=False):
    st.markdown(
        """
- Put one vector on each line, using spaces or commas between coordinates.
- The supplied basis must already be mutually orthogonal.
- Dependent or zero new vectors are skipped and reported.
- Modified Gram-Schmidt subtracts each projection from the running residual.
        """
    )

input_column, settings_column = st.columns([2, 1])

with input_column:
    basis_text = st.text_area(
        "Existing orthogonal basis (optional)",
        value=DEFAULT_BASIS,
        height=140,
        help="Leave blank to start with no existing basis.",
    )
    new_vectors_text = st.text_area(
        "New vectors",
        value=DEFAULT_NEW_VECTORS,
        height=140,
        help="These vectors are orthogonalized and returned as the result.",
    )

with settings_column:
    normalize = st.checkbox(
        "Normalize new vectors",
        value=False,
        help="Scale each retained new vector to length 1.",
    )
    tolerance = st.number_input(
        "Dependence tolerance",
        min_value=0.0,
        value=1e-10,
        format="%.2e",
        help="A residual at most tolerance × the original norm is skipped.",
    )
    show_steps = st.checkbox(
        "Show projection steps",
        value=False,
        help="Display the algorithm's intermediate residuals.",
    )
    run = st.button("Run Gram-Schmidt", type="primary", use_container_width=True)

if run:
    try:
        basis = parse_vectors(basis_text, "Existing basis", required=False)
        new_vectors = parse_vectors(new_vectors_text, "New vectors")

        trace = StringIO()
        with warnings.catch_warnings(record=True) as captured_warnings:
            warnings.simplefilter("always")
            with redirect_stdout(trace):
                result = gram_schmidt(
                    new_vectors,
                    basis=basis or None,
                    normalize=normalize,
                    tol=tolerance,
                    verbose=show_steps,
                )

        st.session_state["result"] = result
        st.session_state["basis"] = basis
        st.session_state["trace"] = trace.getvalue()
        st.session_state["warnings"] = [str(item.message) for item in captured_warnings]
        st.session_state["input_count"] = len(new_vectors)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
        st.stop()

if "result" in st.session_state:
    result = st.session_state["result"]
    basis = st.session_state["basis"]
    full_result = basis + result

    st.subheader("Result")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Input vectors", st.session_state["input_count"])
    metric_columns[1].metric("Independent vectors", len(result))
    metric_columns[2].metric("Dimension", len(full_result[0]) if full_result else "—")

    if st.session_state["warnings"]:
        for message in st.session_state["warnings"]:
            st.warning(message)

    if result:
        st.caption(
            "The existing basis is unchanged; the vectors below are the newly "
            "generated orthogonal vectors."
        )
        render_vectors(result, start_index=len(basis) + 1)

        if is_orthogonal(full_result):
            st.success("The supplied basis and generated vectors are mutually orthogonal.")
        else:
            st.warning("The displayed vectors are not orthogonal within the verification tolerance.")
    else:
        st.info("Every new vector was dependent on the earlier vectors or was zero.")

    if st.session_state["trace"]:
        with st.expander("Projection steps"):
            st.code(st.session_state["trace"], language="text")

st.divider()
st.caption("Modified Gram-Schmidt • NumPy computation • educational tool")
