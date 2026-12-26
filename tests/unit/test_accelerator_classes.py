from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pytest

from omc3.model import manager
from omc3.model.accelerators.accelerator import Accelerator, AcceleratorDefinitionError
from omc3.model.accelerators.generic import Generic
from omc3.model.accelerators.lhc import Lhc
from omc3.model.accelerators.skekb import SKekB
from omc3.model.constants import TWISS_ELEMENTS_DAT

if TYPE_CHECKING:
    from tfs import TfsDataFrame

INPUTS = Path(__file__).parent.parent / 'inputs'
MODEL_INJ_BEAM1 = INPUTS / "models" / "2022_inj_b1_adt"
MODEL_INJ_BEAM2 = INPUTS / "models" / "2022_inj_b2_adt"

# the tests load an existing model, test if the accel class can find the "nearest" BPM,
# removes this BPM, test for the second option
# removes also this, test if it fails

@pytest.mark.basic
def test_lhc_adt_b1():
    accel = Lhc(model_dir=MODEL_INJ_BEAM1, beam=1, year="2022")

    _check_exciter_bpm_detection(accel, "X", "BPMWA.B5L4.B1", "BPMWA.A5L4.B1")
    _check_exciter_bpm_detection(accel, "Y", "BPMWA.B5R4.B1", "BPMWA.A5R4.B1")

@pytest.mark.basic
def test_lhc_adt_b2():
    accel = Lhc(model_dir=MODEL_INJ_BEAM2, beam=2, year="2022")

    _check_exciter_bpm_detection(accel, "X", "BPMWA.B5R4.B2", "BPMWA.A5R4.B2")
    _check_exciter_bpm_detection(accel, "Y", "BPMWA.B5L4.B2", "BPMWA.A5L4.B2")

@pytest.mark.basic
def test_skekb():

    accel = SKekB(ring="ler")
    assert accel.ring == "ler"

    # try invalid value
    with pytest.raises(AcceleratorDefinitionError):
        accel.ring = "Beam1"


@pytest.mark.basic
def test_generic_element_patterns():
    names = ["BPM1", "MON.1", "MON.2", "QUAD"]
    accel = manager.get_accelerator(
        accel="generic", bpm_regex=r"^MON\.", arc_bpm_regex=r"^MON\.2$", magnet_regex="^Q"
    )
    assert accel.get_element_types_mask(names, ["bpm"]).tolist() == [False, True, True, False]
    assert accel.get_element_types_mask(names, ["arc_bpm", "magnet"]).tolist() == [
        False, False, True, True
    ]

    default = Generic({})
    assert default.get_element_types_mask(names, ["bpm"]).tolist() == [True, False, False, False]
    assert default.get_element_types_mask(names, ["magnet"]).all()
    assert Generic.get_element_types_mask(names, ["bpm"]).tolist() == [True, False, False, False]


@pytest.mark.basic
def test_generic_invalid_regex():
    with pytest.raises(AcceleratorDefinitionError, match="magnet_regex"):
        Generic(magnet_regex="[")


@pytest.fixture
def generic_model_dir(tmp_path):
    (tmp_path / TWISS_ELEMENTS_DAT).write_text(
        '@ Q1 %le 0.2\n@ Q2 %le 0.3\n* NAME S\n$ %s %le\n"BPM1" 1.0\n"MON.1" 2.0\n'
    )
    return tmp_path


@pytest.mark.basic
def test_generic_element_patterns_from_model(generic_model_dir):
    accel = Generic(["--model_dir", str(generic_model_dir), "--bpm_regex", r"^MON\."])
    assert accel.model.index.tolist() == ["MON.1"]
    assert accel.get_element_types_mask(accel.elements.index, ["arc_bpm"]).tolist() == [False, True]


class _MonitorAccelerator(Generic):
    RE_DICT: ClassVar[dict[str, str]] = {"bpm": r"^MON\.", "arc_bpm": r"^MON\.2$", "magnet": "^Q"}


@pytest.mark.basic
def test_generic_subclass_patterns(generic_model_dir):
    names = ["BPM1", "MON.1", "MON.2", "QUAD"]
    default = _MonitorAccelerator(model_dir=generic_model_dir)
    changed = _MonitorAccelerator(model_dir=generic_model_dir, magnet_regex="^B")
    assert default.model.index.tolist() == changed.model.index.tolist() == ["MON.1"]
    arc = changed.get_element_types_mask(names, ["arc_bpm"])
    assert arc.tolist() == [False, False, True, False]
    assert changed.get_element_types_mask(names, ["magnet"]).tolist() == [True, False, False, False]
    for original in (default, _MonitorAccelerator):
        magnets = original.get_element_types_mask(names, ["magnet"])
        assert magnets.tolist() == [False, False, False, True]

    bpm = _MonitorAccelerator(bpm_regex="^B")
    mask = bpm.get_element_types_mask(names, ["arc_bpm", "magnet"])
    assert mask.tolist() == [True, False, False, True]


@pytest.mark.basic
def test_generic_subclass_without_regex_parameters(generic_model_dir):
    class MonitorWithOwnParameters(_MonitorAccelerator):
        @staticmethod
        def get_parameters():
            return Accelerator.get_parameters()

    accel = MonitorWithOwnParameters(model_dir=generic_model_dir)
    assert accel.model.index.tolist() == ["MON.1"]


@pytest.mark.basic
def test_generic_subclass_mask_override():
    class MonitorWithAlias(_MonitorAccelerator):
        @classmethod
        def get_element_types_mask(cls, list_of_elements, types):
            if types == ["pickup"]:
                types = ["bpm"]
            return super().get_element_types_mask(list_of_elements, types)

    accel = MonitorWithAlias({})
    assert accel.get_element_types_mask(["BPM1", "MON.1"], ["pickup"]).tolist() == [False, True]


# ---- Helper function -----------------------------------------------------------------------------

def _check_exciter_bpm_detection(accel: Accelerator, plane: str, nearest_bpm: str, second_bpm: str):
    model: TfsDataFrame = accel.model

    ((_, bpm_name), _) = accel.get_exciter_bpm(plane, model.index.to_list())
    assert bpm_name == nearest_bpm

    model.drop(nearest_bpm, inplace=True)

    ((_, bpm_name), _) = accel.get_exciter_bpm(plane, model.index.to_list())
    assert bpm_name == second_bpm

    model.drop(second_bpm, inplace=True)

    with pytest.raises(KeyError):
        accel.get_exciter_bpm(plane, model.index.to_list())
