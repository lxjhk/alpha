# alpha/dashboard/app.py
from __future__ import annotations

import os
from pathlib import Path

import dash
import dash_bootstrap_components as dbc
from dash import dcc, html


def results_dir() -> Path:
    return Path(os.environ.get("ALPHA_RESULTS_DIR", "results"))


def create_app(results_dir_path: Path | None = None) -> dash.Dash:
    if results_dir_path is not None:
        os.environ["ALPHA_RESULTS_DIR"] = str(results_dir_path)

    app = dash.Dash(
        __name__,
        use_pages=True,
        pages_folder=str(Path(__file__).parent / "pages"),
        external_stylesheets=[dbc.themes.BOOTSTRAP],
        suppress_callback_exceptions=True,
    )
    app.layout = dbc.Container(
        [
            dbc.NavbarSimple(
                brand="Alpha Research Platform",
                color="dark",
                dark=True,
                children=[
                    dbc.NavItem(dbc.NavLink("Browser", href="/")),
                ],
            ),
            dcc.Location(id="url", refresh=False),
            dash.page_container,
        ],
        fluid=True,
    )
    return app


def main(port: int = 8050) -> None:
    app = create_app(results_dir())
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
