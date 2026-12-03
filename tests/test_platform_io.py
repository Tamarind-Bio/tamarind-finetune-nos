"""How a single-file input reaches the script."""

import json

import pytest

from nos_prep import TamarindInputError
from platform_io import single_path


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("/app/inputs/csvFile.csv", "/app/inputs/csvFile.csv"),  # a single-file input: a path
        (["/app/inputs/a.csv"], "/app/inputs/a.csv"),  # a one-element list
        (json.dumps(["/app/inputs/a.csv"]), "/app/inputs/a.csv"),  # a JSON array, the shape a list input is staged in
        ("['/app/inputs/a.csv']", "/app/inputs/a.csv"),  # its Python repr
        (None, None),
        ("", None),
        ("None", None),
        ([], None),
    ],
)
def test_single_path_unwraps_every_shape_a_file_input_can_arrive_in(value, expected):
    assert single_path(value) == expected


def test_single_path_refuses_several_files_with_the_callers_error():
    with pytest.raises(TamarindInputError, match="expected one file, got 2"):
        single_path(json.dumps(["/a.csv", "/b.csv"]), "csvFile", TamarindInputError)
