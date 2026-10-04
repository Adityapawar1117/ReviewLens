"""Customer Review Report Generator: Streamlit UI entry point (thin)."""
from __future__ import annotations


def main() -> None:
    """Streamlit application main entry point."""
    import streamlit as st  # lazy import

    st.set_page_config(page_title="Customer Review Report Generator", layout="wide")
    st.title("Customer Review Report Generator")
    st.write("Thin UI layer. Pipeline logic runs through pipeline.orchestrator.")


if __name__ == "__main__":
    main()
