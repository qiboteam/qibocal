import io
import pathlib

import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader
from plotly.offline import get_plotlyjs_version

from qibocal.auto.history import History
from qibocal.auto.operation import QubitId, QubitPairId
from qibocal.auto.output import Output
from qibocal.auto.task import Completed
from qibocal.config import log
from qibocal.protocols.plotting import apply_template
from qibocal.web.report import (
    SCRIPT,
    STYLES,
    TEMPLATES,
    Report,
    report_css_styles,
    report_script,
)

ReportOutcome = tuple[list[go.Figure], str]
"""Report produced by protocol."""


def generate_figures_and_report(
    node: Completed, target: QubitId | QubitPairId | list[QubitId]
) -> ReportOutcome:
    """Calling protocol plot by checking if fit has been performed.

    It operates on a completed `node` and a specific protocol `target`, generating
    a report outcome (cf. `ReportOutcome`).
    """
    if node.results is None:
        # plot acquisition data
        figures, fitting_report = node.task.operation.report(
            data=node.data, fit=None, target=target
        )
    elif target not in node.results:
        # plot acquisition data and message for unsuccessful fit
        figures = node.task.operation.report(data=node.data, fit=None, target=target)[0]
        fitting_report = "An error occurred when performing the fit."
    else:
        # plot acquisition and fit
        figures, fitting_report = node.task.operation.report(
            data=node.data, fit=node.results, target=target
        )
    return apply_template(figures), fitting_report


def plotter(
    node: Completed, target: QubitId | QubitPairId | list[QubitId]
) -> tuple[str, str]:
    """Run plotly pipeline for generating html.

    Performs conversions of plotly figures in html rendered code for
    completed node on specific target.
    """
    figures, fitting_report = generate_figures_and_report(node, target)
    buffer = io.StringIO()
    html_list = []
    for figure in figures:
        figure.write_html(buffer, include_plotlyjs=False, full_html=False)
        buffer.seek(0)
        html_list.append(buffer.read())
    buffer.close()
    all_html = "".join(html_list)
    return all_html, fitting_report


def report(path: pathlib.Path, history: History | None = None):
    """Report generation.

    Generates the report for protocol dumped in `path`.
    Executor can be passed to generate report on the fly.
    """

    if (path / "index.html").exists():  # pragma: no cover
        log.warning(f"Regenerating {path}/index.html")
    # load meta
    output = Output.load(path)

    if history is None:
        history = output.history

    env = Environment(loader=FileSystemLoader(TEMPLATES))
    template = env.get_template("template.html")
    html = template.render(
        is_static=True,
        plotlyjs_version=get_plotlyjs_version(),
        css_styles=report_css_styles(STYLES),
        js_script=report_script(SCRIPT),
        path=path,
        title=path.name,
        report=Report(
            path=path,
            history=history,
            meta=output.meta.dump(),
            plotter=plotter,
        ),
    )

    (path / "index.html").write_text(html, encoding="utf-8")
