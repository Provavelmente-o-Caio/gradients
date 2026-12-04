from plotly.graph_objects import Figure

ARTICLE_WIDTH = 900
ARTICLE_FONT_SIZE = 20
ARTICLE_TITLE_SIZE = 26
ARTICLE_AXIS_TITLE_SIZE = 22
ARTICLE_TICK_SIZE = 18
ARTICLE_LEGEND_SIZE = 16
ARTICLE_MARGIN = {"l": 90, "r": 220, "t": 100, "b": 80}


def apply_article_style(figure: Figure, *, height: int) -> Figure:
    """Increase font sizes and margins so the figure stays legible in print."""
    figure.update_layout(
        width=ARTICLE_WIDTH,
        height=height,
        font={"size": ARTICLE_FONT_SIZE},
        title_font={"size": ARTICLE_TITLE_SIZE},
        legend={
            "x": 1.02,
            "xanchor": "left",
            "y": 1,
            "yanchor": "top",
            "font": {"size": ARTICLE_LEGEND_SIZE},
        },
        margin=ARTICLE_MARGIN,
    )
    figure.update_xaxes(
        title_font={"size": ARTICLE_AXIS_TITLE_SIZE},
        tickfont={"size": ARTICLE_TICK_SIZE},
    )
    figure.update_yaxes(
        title_font={"size": ARTICLE_AXIS_TITLE_SIZE},
        tickfont={"size": ARTICLE_TICK_SIZE},
    )
    figure.update_annotations(font_size=ARTICLE_AXIS_TITLE_SIZE)
    return figure
