from __future__ import annotations

import re
from functools import partial
from typing import TYPE_CHECKING

from generic_parser import EntryPoint

from omc3.model.accelerators.accelerator import (
    AccElementTypes,
    Accelerator,
    AcceleratorDefinitionError,
)

if TYPE_CHECKING:
    from generic_parser import EntryPointParameters


class Generic(Accelerator):
    """Use MAD-X compatible regular expressions to select elements by name."""

    NAME = "generic"

    @staticmethod
    def get_parameters() -> EntryPointParameters:
        params = Accelerator.get_parameters()
        params.add_parameter(
            name="bpm_regex", type=str, default=Generic.RE_DICT[AccElementTypes.BPMS],
            help="Pattern for BPM names.",
        )
        params.add_parameter(
            name="arc_bpm_regex", type=str,
            help="Pattern for arc BPM names. Defaults to bpm_regex.",
        )
        params.add_parameter(
            name="magnet_regex", type=str, default=Generic.RE_DICT[AccElementTypes.MAGNETS],
            help="Pattern for magnet names.",
        )
        return params

    def __init__(self, *args, **kwargs) -> None:
        parser = EntryPoint(self.get_parameters(), strict=True)
        opt = parser.parse(*args, **kwargs)
        self.RE_DICT = {
            AccElementTypes.BPMS: opt.bpm_regex,
            AccElementTypes.ARC_BPMS: opt.bpm_regex if opt.arc_bpm_regex is None else opt.arc_bpm_regex,
            AccElementTypes.MAGNETS: opt.magnet_regex,
        }
        for name, pattern in self.RE_DICT.items():
            try:
                re.compile(pattern)
            except re.error as exc:
                raise AcceleratorDefinitionError(f"Invalid {name}_regex: {exc}") from exc

        # Keep the class method available with its default patterns for callers without a model.
        self.get_element_types_mask = partial(self._get_element_types_mask, self.RE_DICT)
        super().__init__(opt)
