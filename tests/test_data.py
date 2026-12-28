import numpy as np
import pandas as pd
import pytest
from src.data import validate


@pytest.fixture
def panel():
    return pd.DataFrame(
        [
            (d, g, 1, g, 10, 2)
            for d in pd.date_range("2020-11-03", "2020-12-17")
            for g in [1, 2]
        ],
        columns=["date", "geo", "pair", "assignment", "response", "cost"],
    )


def test_inclusive_periods(panel):
    df = validate(panel, 1)
    assert df.groupby("period").size().to_dict() == {
        "pre": 2,
        "experiment": 56,
        "cooldown": 30,
        "after": 2,
    }
    assert list(
        df[df.geo == 1]
        .set_index("date")
        .period.loc[["2020-11-04", "2020-12-01", "2020-12-02", "2020-12-16"]]
    ) == ["experiment", "experiment", "cooldown", "cooldown"]


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda d: d.drop(columns="cost"), "Missing columns"),
        (lambda d: pd.concat([d, d.iloc[:1]]), "Duplicate"),
        (lambda d: d.iloc[1:], "coverage"),
        (lambda d: d.assign(assignment=1), "complete pairs"),
        (lambda d: d.assign(assignment=3), "Unknown"),
        (lambda d: d.assign(pair=np.where(d.index == 0, 3, 1)), "Inconsistent"),
        (
            lambda d: d.assign(assignment=np.where(d.index == 0, 2, d.assignment)),
            "Inconsistent",
        ),
        (lambda d: d.assign(geo=0.1), "identifier"),
        (lambda d: d.assign(response=np.nan), "missing"),
        (lambda d: d.assign(cost=np.inf), "Non-finite"),
        (lambda d: d.assign(date="bad"), "ISO8601"),
    ],
)
def test_invalid_panel(panel, edit, message):
    with pytest.raises(ValueError, match=message):
        validate(edit(panel), 1)
